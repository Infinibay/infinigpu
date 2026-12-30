# InfiniGPU Host — HyperionCtl Unix Socket NDJSON Client (`/run/hyperion/<vm>.ctl`)
# Owns:    `HyperionCtlClient`, verified HID scancode/coord scaling, NDJSON input/resize builders, `frame_ready` drain.
# Flow:    stream_server RX -> hyperion_ctl.{forward_input!, drain_incoming_frame_ready!} -> Hyperion `.ctl` socket
# Failure: Auto-reconnects once on stale/reset Unix socket; closes fd via RAII `Drop` (never leaks FDs).
# Debug:   INFINIGPU_DEBUG=input|video; queries `vm.framebuffer_info` & `vm.audio_info` at connect.

module InfiniGpuHostHyperionCtl

import std.data.json as json
import std.os.ffi as ffi
import std.os.sys as sys
import infinigpu_proto.messages as messages

extern_spec("hctl_libc")
  def c_close(fd: Int32) -> Int32 as "close"
  def c_socket(domain: Int32, ty: Int32, proto: Int32) -> Int32 as "socket"
  def c_connect(fd: Int32, addr: RawPtr, addrlen: UInt32) -> Int32 as "connect"
  def c_send(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "send"
  def c_recv(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "recv"
end

const POSIX_AF_UNIX: Int32 = 1_i32
const POSIX_SOCK_STREAM: Int32 = 1_i32
const POSIX_SOCK_CLOEXEC: Int32 = 524_288_i32
const POSIX_MSG_DONTWAIT: Int32 = 64_i32
const POSIX_MSG_NOSIGNAL: Int32 = 16_384_i32

# ============================================================================
# Formally Verified HID Coordinate & Scancode Contracts
# ============================================================================

# Scales guest pixel coordinate `coord` in `[0, dim - 1]` to Hyperion HID range `[0, 32767]`.
pub verified total def hyperion_abs_coord(coord: UInt64, dim: UInt64) -> res: UInt64
  requires dim >= 1_u64 && dim <= 7680_u64
  ensures  res <= 32_767_u64

  return 0_u64 if dim <= 1_u64
  max_p = dim - 1_u64
  clamped = if coord > max_p then max_p else coord end
  scaled = (clamped * 32_767_u64) / max_p
  if scaled > 32_767_u64 then 32_767_u64 else scaled end
end

# Normalizes XT Set 1 scancodes into Hyperion's 8-bit extended range (`0x01..0xFF`),
# converting `0xE0XX` two-byte extended codes into `(base | 0x80)` and rejecting 0/invalid.
pub verified total def normalize_hyperion_scancode(sc: UInt32) -> res: UInt32
  ensures res <= 255_u32
  ensures (sc >= 1_u32 && sc <= 255_u32 ==> res == sc)

  if sc >= 1_u32 && sc <= 255_u32
    sc
  elsif sc >= 0xE001_u32 && sc <= 0xE07F_u32
    (sc & 0x7F_u32) | 0x80_u32
  else
    0_u32
  end
end

pub def build_hyperion_input_ndjson(
  req_id: UInt64,
  ev: messages.InputEvent,
  fb_w: UInt16,
  fb_h: UInt16
) -> Option[String]
  w_u64 = if fb_w == 0_u16 then 1280_u64 elsif fb_w > 7680_u16 then 7680_u64 else fb_w.to_u64 end
  h_u64 = if fb_h == 0_u16 then 720_u64 elsif fb_h > 4320_u16 then 4320_u64 else fb_h.to_u64 end
  match ev
  when messages.InputEvent::Key(sc, pressed)
    norm_sc = normalize_hyperion_scancode(sc)
    return None if norm_sc == 0_u32
    p = if pressed then "true" else "false" end
    Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"key\",\"scancode\":#{norm_sc},\"pressed\":#{p}}\n")
  when messages.InputEvent::MouseMove(x, y, abs)
    if abs
      px = if x < 0_i32 then 0_i32 else x end
      py = if y < 0_i32 then 0_i32 else y end
      ax = hyperion_abs_coord(px.to_u64, w_u64)
      ay = hyperion_abs_coord(py.to_u64, h_u64)
      Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"mouse_move\",\"x\":#{px},\"y\":#{py},\"absolute\":true,\"abs_x\":#{ax},\"abs_y\":#{ay}}\n")
    else
      return None if x == 0_i32 && y == 0_i32
      Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"mouse_move\",\"x\":#{x},\"y\":#{y},\"absolute\":false,\"abs_x\":0,\"abs_y\":0}\n")
    end
  when messages.InputEvent::MouseButton(btn, pressed)
    return None if btn > 5_u8
    p = if pressed then "true" else "false" end
    Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"mouse_button\",\"button\":#{btn},\"pressed\":#{p}}\n")
  when messages.InputEvent::MouseWheel(dx, dy)
    return None if dx == 0_i16 && dy == 0_i16
    Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"mouse_wheel\",\"dx\":#{dx},\"dy\":#{dy}}\n")
  when messages.InputEvent::Stylus(x, y, pressure, _tx, _ty, _btns, in_range)
    if in_range || pressure > 0.0
      px = if x < 0_i32 then 0_i32 else x end
      py = if y < 0_i32 then 0_i32 else y end
      ax = hyperion_abs_coord(px.to_u64, w_u64)
      ay = hyperion_abs_coord(py.to_u64, h_u64)
      Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"mouse_move\",\"x\":#{px},\"y\":#{py},\"absolute\":true,\"abs_x\":#{ax},\"abs_y\":#{ay}}\n")
    else
      None
    end
  when messages.InputEvent::Resize(rw, rh)
    cw = if rw < 640_u16 then 640_u16 elsif rw > 3840_u16 then 3840_u16 else rw - (rw % 2_u16) end
    ch = if rh < 480_u16 then 480_u16 elsif rh > 2160_u16 then 2160_u16 else rh - (rh % 2_u16) end
    Some("{\"id\":\"rs-#{req_id}\",\"op\":\"vm.set_display_size\",\"width\":#{cw},\"height\":#{ch}}\n")
  when _
    None
  end
end

# ============================================================================
# AF_UNIX Socket Helpers & RAII `HyperionCtlClient`
# ============================================================================

def ctl_unix_connect_fd(ctl_sock_path: StrView) -> Result[Int32, String]
  p = ctl_sock_path.trim
  return Err("empty hyperion ctl socket path") if p.byte_len == 0 || p.byte_len >= 108
  fd = trusted(reason: "create AF_UNIX SOCK_STREAM|SOCK_CLOEXEC socket for HyperionCtl") do
    hctl_libc.c_socket(POSIX_AF_UNIX, POSIX_SOCK_STREAM | POSIX_SOCK_CLOEXEC, 0_i32)
  end
  return Err("hyperion ctl socket() failed") if fd < 0_i32

  mut sa = Array[UInt8].with_capacity(110_u64)
  sa.resize!(110_u64)
  sa[0] = 1_u8
  sa[1] = 0_u8
  for i in 0...p.byte_len
    sa[2 + i] = p[i]
  end
  sa[2 + p.byte_len] = 0_u8
  addrlen = (2 + p.byte_len + 1).to_u32
  rc = trusted(reason: "connect AF_UNIX HyperionCtl socket with validated sockaddr_un length <= 110") do
    hctl_libc.c_connect(fd, sa.as_ptr, addrlen)
  end
  if rc < 0_i32
    trusted(reason: "close fd after HyperionCtl connect failure") do _ = hctl_libc.c_close(fd) end
    return Err("hyperion ctl connect failed for #{p}")
  end
  Ok(fd)
end

def ctl_send_all_fd_blocking(fd: Int32, data: Bytes) -> Bool
  return false if fd < 0_i32
  mut off: UInt64 = 0_u64
  while off < data.size
    rem = data.size - off
    n = trusted(reason: "send validated query slice to HyperionCtl AF_UNIX fd with MSG_NOSIGNAL") do
      hctl_libc.c_send(fd, ffi.ptr_add(data.as_ptr, off), rem, POSIX_MSG_NOSIGNAL)
    end
    return false if n <= 0
    off += n.to_u64
  end
  true
end

# Non-blocking NDJSON send for input events: returns 1 on full write, 0 if send
# buffer is temporarily full (never blocks RX/Ping!), and -1 on broken/closed fd.
def ctl_send_nonblock_fd(fd: Int32, data: Bytes) -> Int32
  return -1_i32 if fd < 0_i32
  rev = match sys.poll_fd(fd, sys.POLLOUT | sys.POLLERR | sys.POLLHUP, 0_i32)
  when Ok(r)  then r
  when Err(_) then return -1_i32
  end
  return -1_i32 if (rev & (sys.POLLERR | sys.POLLHUP)) != 0_i32
  return 0_i32 if (rev & sys.POLLOUT) == 0_i32
  mut off: UInt64 = 0_u64
  while off < data.size
    rem = data.size - off
    n = trusted(reason: "non-blocking send to HyperionCtl AF_UNIX fd with MSG_NOSIGNAL|MSG_DONTWAIT") do
      hctl_libc.c_send(fd, ffi.ptr_add(data.as_ptr, off), rem, POSIX_MSG_NOSIGNAL | POSIX_MSG_DONTWAIT)
    end
    if n > 0
      off += n.to_u64
    elsif off == 0_u64
      return 0_i32
    else
      # Already started writing this NDJSON line; wait at most 2ms to avoid tearing line framing.
      wrev = match sys.poll_fd(fd, sys.POLLOUT | sys.POLLERR | sys.POLLHUP, 2_i32)
      when Ok(r)  then r
      when Err(_) then return -1_i32
      end
      return -1_i32 if (wrev & sys.POLLOUT) == 0_i32 || (wrev & (sys.POLLERR | sys.POLLHUP)) != 0_i32
    end
  end
  1_i32
end

def extract_ctl_shm_path(line: StrView) -> Option[String]
  match json.path_raw(line, "result")
  when Some(res_raw)
    match json.get_str(res_raw, "shm_path")
    when Some(p) then return Some(p)
    when None
      match json.get_str(res_raw, "path")
      when Some(p2) then return Some(p2)
      when None     then ()
      end
    end
  when None
    ()
  end
  match json.get_str(line, "shm_path")
  when Some(p) then Some(p)
  when None    then json.get_str(line, "path")
  end
end

def chunk_contains_frame_ready?(buf: Array[UInt8], n: Int64) -> Bool
  return false if n < 11
  lim = n - 10
  for i in 0...lim
    if buf[i] == 102_u8 && buf[i + 1] == 114_u8 && buf[i + 2] == 97_u8 &&
       buf[i + 3] == 109_u8 && buf[i + 4] == 101_u8 && buf[i + 5] == 95_u8 &&
       buf[i + 6] == 114_u8 && buf[i + 7] == 101_u8 && buf[i + 8] == 97_u8 &&
       buf[i + 9] == 100_u8 && buf[i + 10] == 121_u8
      return true
    end
  end
  false
end

pub struct HyperionCtlClient
  fd: Int32
  sock_path: String
  req_seq: UInt64
  pending_frame_ready: Bool
end

impl Drop for HyperionCtlClient
  def drop!
    self.close!
  end
end

impl HyperionCtlClient
  pub def empty -> HyperionCtlClient
    HyperionCtlClient.new(fd: -1_i32, sock_path: "", req_seq: 1_u64, pending_frame_ready: false)
  end

  pub def active? -> Bool = @fd >= 0_i32
  pub def fd -> Int32 = @fd

  pub def connect_in_place!(ctl_sock_path: StrView) -> Result[Unit, String]
    self.close!
    @sock_path = ctl_sock_path.trim.to_string
    @fd = try ctl_unix_connect_fd(@sock_path)
    @pending_frame_ready = false
    Ok(Unit)
  end

  pub def connect(ctl_sock_path: StrView) -> Result[HyperionCtlClient, String]
    new_fd = try ctl_unix_connect_fd(ctl_sock_path)
    Ok(HyperionCtlClient.new(fd: new_fd, sock_path: ctl_sock_path.trim.to_string, req_seq: 1_u64, pending_frame_ready: false))
  end

  def read_ndjson_line_timeout!(timeout_ms: Int32) -> Result[String, String]
    return Err("hyperion ctl closed") if @fd < 0_i32
    mut out = String.with_capacity(256)
    mut ch = Array[UInt8].with_capacity(1_u64)
    ch.resize!(1_u64)
    while out.byte_len < 65_536
      revents = match sys.poll_fd(@fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, timeout_ms)
      when Ok(r)  then r
      when Err(e) then return Err("hyperion ctl poll failed: #{e.message}")
      end
      return Err("hyperion ctl read timeout") if revents == 0_i32
      return Err("hyperion ctl poll error") if (revents & sys.POLLERR) != 0_i32
      return Err("hyperion ctl peer closed") if (revents & sys.POLLIN) == 0_i32
      got = trusted(reason: "read 1 byte from ready HyperionCtl AF_UNIX fd") do
        hctl_libc.c_recv(@fd, ch.as_mut_ptr, 1_u64, POSIX_MSG_DONTWAIT)
      end
      return Err("hyperion ctl EOF") if got <= 0
      b = ch[0]
      break if b == 10_u8
      out.push_byte!(b) if b != 13_u8
    end
    Ok(out)
  end

  # Non-blocking drain returning `true` if `"frame_ready"` appeared in any chunk (including during prior `forward_input!`).
  pub def drain_incoming_frame_ready! -> Bool
    mut saw_frame_ready = @pending_frame_ready
    @pending_frame_ready = false
    return saw_frame_ready if @fd < 0_i32
    mut scratch = Array[UInt8].with_capacity(4096_u64)
    scratch.resize!(4096_u64)
    for _step in 0...32
      revents = match sys.poll_fd(@fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, 0_i32)
      when Ok(r)  then r
      when Err(_) then break
      end
      if (revents & sys.POLLERR) != 0_i32
        self.close!
        break
      end
      if (revents & sys.POLLIN) != 0_i32
        n = trusted(reason: "non-blocking drain of HyperionCtl replies/events into 4096B scratch") do
          hctl_libc.c_recv(@fd, scratch.as_mut_ptr, 4096_u64, POSIX_MSG_DONTWAIT)
        end
        if n > 0
          if !saw_frame_ready && chunk_contains_frame_ready?(scratch, n)
            saw_frame_ready = true
          end
        elsif n == 0
          self.close!
          break
        else
          break
        end
      elsif (revents & sys.POLLHUP) != 0_i32
        self.close!
        break
      else
        break
      end
    end
    saw_frame_ready
  end

  pub def drain_incoming! -> UInt64
    return 0_u64 if @fd < 0_i32
    mut drained: UInt64 = 0_u64
    mut scratch = Array[UInt8].with_capacity(4096_u64)
    scratch.resize!(4096_u64)
    for _step in 0...32
      revents = match sys.poll_fd(@fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, 0_i32)
      when Ok(r)  then r
      when Err(_) then break
      end
      if (revents & sys.POLLERR) != 0_i32
        self.close!
        break
      end
      if (revents & sys.POLLIN) != 0_i32
        n = trusted(reason: "non-blocking drain of HyperionCtl replies/events into 4096B scratch") do
          hctl_libc.c_recv(@fd, scratch.as_mut_ptr, 4096_u64, POSIX_MSG_DONTWAIT)
        end
        if n > 0
          drained += n.to_u64
          if !@pending_frame_ready && chunk_contains_frame_ready?(scratch, n)
            @pending_frame_ready = true
          end
        elsif n == 0
          self.close!
          break
        else
          break
        end
      elsif (revents & sys.POLLHUP) != 0_i32
        self.close!
        break
      else
        break
      end
    end
    drained
  end

  def query_shm_path_for_op!(prefix: StrView, op: StrView) -> Result[String, String]
    return Err("hyperion ctl not connected") if @fd < 0_i32
    _ = self.drain_incoming!
    id = @req_seq
    @req_seq += 1_u64
    req_id = "#{prefix}-#{id}"
    req = "{\"id\":\"#{req_id}\",\"op\":\"#{op}\"}\n"
    if !ctl_send_all_fd_blocking(@fd, req.as_bytes)
      self.close!
      return Err("hyperion ctl write failed for #{op}")
    end
    for _attempt in 0...32
      line = try self.read_ndjson_line_timeout!(1500_i32)
      next if line.trim.byte_len == 0
      next if json.get_str(line, "event").some? && json.get_str(line, "id").none?
      match json.get_str(line, "id")
      when Some(got_id)
        next if got_id != req_id && !extract_ctl_shm_path(line).some?
      when None
        ()
      end
      match extract_ctl_shm_path(line)
      when Some(p) then return Ok(p)
      when None    then return Err("#{op} response missing shm_path")
      end
    end
    Err("#{op} timed out waiting for matching response")
  end

  pub def query_framebuffer_shm_path! -> Result[String, String]
    self.query_shm_path_for_op!("fb", "vm.framebuffer_info")
  end

  pub def query_audio_shm_path! -> Result[String, String]
    self.query_shm_path_for_op!("au", "vm.audio_info")
  end

  pub def forward_input!(ev: messages.InputEvent, fb_w: UInt16, fb_h: UInt16) -> Bool
    id = @req_seq
    @req_seq += 1_u64
    line = match build_hyperion_input_ndjson(id, ev, fb_w, fb_h)
    when Some(l) then l
    when None    then return false
    end
    _ = self.drain_incoming!
    if @fd < 0_i32 && @sock_path.byte_len > 0
      match ctl_unix_connect_fd(@sock_path)
      when Ok(nfd) then @fd = nfd
      when Err(_)  then return false
      end
      _ = self.drain_incoming!
    end
    return false if @fd < 0_i32
    rc = ctl_send_nonblock_fd(@fd, line.as_bytes)
    if rc > 0_i32
      _ = self.drain_incoming!
      return true
    elsif rc == 0_i32
      # Socket send buffer temporarily full (Hyperion busy): drop cleanly without blocking Ping/Pong or reconnecting.
      return false
    end
    if @sock_path.byte_len > 0
      self.close!
      match ctl_unix_connect_fd(@sock_path)
      when Ok(nfd)
        @fd = nfd
        _ = self.drain_incoming!
        if ctl_send_nonblock_fd(@fd, line.as_bytes) > 0_i32
          _ = self.drain_incoming!
          return true
        end
        self.close!
      when Err(_)
        ()
      end
    end
    false
  end

  pub def close!
    if @fd >= 0_i32
      f = @fd
      @fd = -1_i32
      trusted(reason: "close HyperionCtl AF_UNIX fd exactly once") do
        _ = hctl_libc.c_close(f)
      end
    end
  end
end
