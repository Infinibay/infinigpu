# InfiniGPU Host — VM File Share Writer & USB Redirection Unix Socket Bridge
# Owns:    `VmFileShareBridge` (2 GiB/10 GiB quota + traversal guard) and `VmUsbRedirBridge` (4 slots).
# Flow:    stream_server RX/TX -> peripheral_bridges -> `<dbus_dir>/shares/<vm>/...` & `<vm>-usb<slot>.sock`
# Failure: Rejects traversal/oversized uploads with `FileTransferAck(ok=false)`; RAII `Drop` closes USB fds.
# Debug:   INFINIGPU_DEBUG=net; returns descriptive ack messages for rejected paths/quotas/slots.

module InfiniGpuHostPeripheralBridges

import std.core.endian as endian
import std.io.fs as fs
import std.os.ffi as ffi
import std.os.sys as sys
import infinigpu_proto.messages as messages

extern_spec("periph_libc")
  def c_socket(domain: Int32, stype: Int32, protocol: Int32) -> Int32 as "socket"
  def c_connect(fd: Int32, addr: RawPtr, addrlen: UInt32) -> Int32 as "connect"
  def c_send(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "send"
  def c_recv(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "recv"
  def c_close(fd: Int32) -> Int32 as "close"
end

const POSIX_AF_UNIX: Int32 = 1_i32
const POSIX_SOCK_STREAM: Int32 = 1_i32
const POSIX_SOCK_CLOEXEC: Int32 = 524_288_i32
const POSIX_MSG_DONTWAIT: Int32 = 64_i32
const POSIX_MSG_NOSIGNAL: Int32 = 16_384_i32

pub const MAX_SINGLE_FILE_TRANSFER_BYTES: UInt64 = 2_147_483_648_u64 # 2 GiB
pub const DEFAULT_VM_SHARE_QUOTA_BYTES: UInt64 = 10_737_418_240_u64  # 10 GiB
pub const MAX_USB_SLOTS: UInt8 = 4_u8

# ============================================================================
# Formally Verified File-Share Quota & USB Slot Range Contracts
# ============================================================================

pub verified total def file_share_write_ok?(
  written_so_far: UInt64,
  chunk_len: UInt64,
  declared_total: UInt64,
  quota_bytes: UInt64
) -> res: Bool
  requires written_so_far <= MAX_SINGLE_FILE_TRANSFER_BYTES
  requires chunk_len <= 16_777_216_u64
  ensures  res ==> (written_so_far + chunk_len <= MAX_SINGLE_FILE_TRANSFER_BYTES && written_so_far + chunk_len <= declared_total && written_so_far + chunk_len <= quota_bytes)

  next_written = written_so_far + chunk_len
  next_written <= MAX_SINGLE_FILE_TRANSFER_BYTES && next_written <= declared_total && next_written <= quota_bytes
end

pub verified total def usb_slot_in_range?(slot: UInt8) -> res: Bool
  ensures res == (slot < 4_u8)

  slot < 4_u8
end

pub verified total def all_usb_slots_valid?(slots: FixedArray[UInt8, 4], count: Int64) -> res: Bool
  requires count >= 0 && count <= 4
  ensures  res == (forall k in 0...count: slots[k] < 4_u8)

  mut i: Int64 = 0
  while i < count
    invariant i >= 0 && i <= count
    invariant forall k in 0...i: slots[k] < 4_u8
    decreases count - i

    return false if slots[i] >= 4_u8
    i += 1
  end
  true
end

pub verified total def file_share_accumulate_chunks(
  initial_written: UInt64,
  chunk_len: UInt64,
  chunks: UInt32,
  declared_total: UInt64,
  quota_bytes: UInt64
) -> res: UInt64
  requires initial_written <= MAX_SINGLE_FILE_TRANSFER_BYTES
  requires initial_written <= declared_total && initial_written <= quota_bytes
  requires chunk_len <= 16_777_216_u64 && chunks <= 64_u32
  ensures  res >= initial_written && res <= MAX_SINGLE_FILE_TRANSFER_BYTES
  ensures  res <= declared_total && res <= quota_bytes

  mut cur: UInt64 = initial_written
  mut c: UInt32 = 0_u32
  while c < chunks
    invariant c <= chunks
    invariant cur >= initial_written && cur <= MAX_SINGLE_FILE_TRANSFER_BYTES
    invariant cur <= declared_total && cur <= quota_bytes
    decreases chunks - c

    if file_share_write_ok?(cur, chunk_len, declared_total, quota_bytes)
      cur += chunk_len
    end
    c += 1_u32
  end
  cur
end

# ============================================================================
# Live VM File Share Writer (`<dbus_dir>/shares/<vm_id>/<rel_path>`)
# ============================================================================

def share_rel_path_safe?(rel_path: StrView) -> Bool
  return false if rel_path.byte_len == 0 || rel_path.byte_len > 1024 || rel_path[0] == 47_u8
  for i in 0...rel_path.byte_len
    b = rel_path[i]
    return false if b == 0_u8 || b == 92_u8 || b == 58_u8 || b < 32_u8 || b == 127_u8
    if b == 46_u8 && i + 1 < rel_path.byte_len && rel_path[i + 1] == 46_u8
      prev_sep = i == 0 || rel_path[i - 1] == 47_u8
      next_sep = (i + 2 == rel_path.byte_len) || rel_path[i + 2] == 47_u8
      return false if prev_sep && next_sep
    end
  end
  true
end

pub struct ActiveFileTransfer
  transfer_id: UInt32
  rel_path: String
  final_path: String
  declared_total: UInt64
  written: UInt64
  buf: Array[UInt8]
end

pub struct VmFileShareBridge
  vm_id: String
  share_dir: String
  quota_bytes: UInt64
  active: Array[ActiveFileTransfer]
end

impl VmFileShareBridge
  pub def create(vm_id: StrView, base_dbus_dir: StrView, quota_bytes: UInt64) -> VmFileShareBridge
    eff_quota = if quota_bytes == 0_u64 then DEFAULT_VM_SHARE_QUOTA_BYTES else quota_bytes end
    VmFileShareBridge.new(
      vm_id: vm_id.to_string,
      share_dir: "#{base_dbus_dir}/shares/#{vm_id}",
      quota_bytes: eff_quota,
      active: Array[ActiveFileTransfer].new
    )
  end

  pub def start_upload!(
    transfer_id: UInt32,
    rel_path: StrView,
    total_bytes: UInt64,
    delete_flag: Bool
  ) -> messages.FileTransferAck
    if !share_rel_path_safe?(rel_path)
      return messages.FileTransferAck.new(
        transfer_id: transfer_id, ok: false, message: "rejected unsafe rel_path", guest_path: None
      )
    end
    if total_bytes > MAX_SINGLE_FILE_TRANSFER_BYTES || total_bytes > @quota_bytes
      return messages.FileTransferAck.new(
        transfer_id: transfer_id, ok: false, message: "file exceeds share quota", guest_path: None
      )
    end
    full_path = "#{@share_dir}/#{rel_path}"
    if delete_flag
      _ = fs.remove_file(full_path)
      return messages.FileTransferAck.new(
        transfer_id: transfer_id, ok: true, message: "deleted", guest_path: Some("/mnt/client-share/#{rel_path}")
      )
    end
    _ = fs.mkdir_all(@share_dir, 493_i32)
    match full_path.rfind_char('/')
    when Some(slash)
      if slash > 0 then _ = fs.mkdir_all(full_path.slice_bytes(0, slash), 493_i32) end
    when None
      ()
    end
    @active.push!(ActiveFileTransfer.new(
      transfer_id: transfer_id, rel_path: rel_path.to_string, final_path: full_path,
      declared_total: total_bytes, written: 0_u64,
      buf: Array[UInt8].with_capacity(if total_bytes < 65_536_u64 then total_bytes else 65_536_u64 end)
    ))
    messages.FileTransferAck.new(
      transfer_id: transfer_id, ok: true, message: "accepted", guest_path: Some("/mnt/client-share/#{rel_path}")
    )
  end

  pub def append_chunk!(transfer_id: UInt32, chunk: Bytes) -> Result[UInt64, String]
    for i in 0...@active.size.to_i64
      if @active[i].transfer_id == transfer_id
        cur_w = @active[i].written
        decl = @active[i].declared_total
        return Err("chunk exceeds transfer quota or declared size") if chunk.size > 16_777_216_u64 || cur_w > MAX_SINGLE_FILE_TRANSFER_BYTES
        return Err("file transfer write exceeds limit") if !file_share_write_ok?(cur_w, chunk.size, decl, @quota_bytes)
        for ci in 0...chunk.size.to_i64
          @active[i].buf.push!(chunk.byte_at(ci.to_u64))
        end
        @active[i].written = cur_w + chunk.size
        return Ok(@active[i].written)
      end
    end
    Err("unknown transfer_id")
  end

  pub def finish_upload!(transfer_id: UInt32) -> messages.FileTransferAck
    mut found_idx: Int64 = -1
    for i in 0...@active.size.to_i64
      if @active[i].transfer_id == transfer_id
        found_idx = i
        break
      end
    end
    if found_idx < 0
      return messages.FileTransferAck.new(transfer_id: transfer_id, ok: false, message: "unknown transfer_id", guest_path: None)
    end
    fp = @active[found_idx].final_path.clone
    rp = @active[found_idx].rel_path.clone
    match fs.write_bytes(fp, @active[found_idx].buf.as_bytes)
    when Ok(_)  then ()
    when Err(e)
      return messages.FileTransferAck.new(
        transfer_id: transfer_id, ok: false, message: "failed to write shared file: #{e.message}", guest_path: None
      )
    end
    mut kept = Array[ActiveFileTransfer].new
    for k in 0...@active.size.to_i64
      if k != found_idx
        e = @active[k]
        kept.push!(ActiveFileTransfer.new(
          transfer_id: e.transfer_id, rel_path: e.rel_path.clone, final_path: e.final_path.clone,
          declared_total: e.declared_total, written: e.written, buf: e.buf.to_a
        ))
      end
    end
    @active = kept
    messages.FileTransferAck.new(
      transfer_id: transfer_id, ok: true, message: "completed", guest_path: Some("/mnt/client-share/#{rp}")
    )
  end

  pub def cancel_upload!(transfer_id: UInt32) -> messages.FileTransferAck
    mut removed = false
    mut kept = Array[ActiveFileTransfer].new
    for k in 0...@active.size.to_i64
      e = @active[k]
      if e.transfer_id == transfer_id
        removed = true
      else
        kept.push!(ActiveFileTransfer.new(
          transfer_id: e.transfer_id, rel_path: e.rel_path.clone, final_path: e.final_path.clone,
          declared_total: e.declared_total, written: e.written, buf: e.buf.to_a
        ))
      end
    end
    @active = kept
    messages.FileTransferAck.new(
      transfer_id: transfer_id, ok: removed,
      message: if removed then "cancelled" else "unknown transfer_id" end,
      guest_path: None
    )
  end
end

# ============================================================================
# Live VM USB Redirection Unix Socket Bridge (`<dbus_dir>/<vm_id>-usb<slot>.sock`)
# ============================================================================

def build_usb_sockaddr_un(path: StrView) -> Result[Array[UInt8], String]
  n = path.byte_len
  return Err("AF_UNIX path empty or >= 108 bytes") if n == 0 || n >= 108
  mut addr = Array[UInt8].with_capacity(110_u64)
  addr.resize!(110_u64)
  b = endian.write_le_u16(POSIX_AF_UNIX.to_u16)
  addr[0] = b[0]; addr[1] = b[1]
  for i in 0...n
    addr[2 + i] = path[i]
  end
  Ok(addr)
end

pub struct VmUsbRedirBridge
  vm_id: String
  dbus_dir: String
  slot_fds: FixedArray[Int32, 4]
end

impl Drop for VmUsbRedirBridge
  def drop!
    self.close_all!
  end
end

impl VmUsbRedirBridge
  pub def create(vm_id: StrView, dbus_dir: StrView) -> VmUsbRedirBridge
    VmUsbRedirBridge.new(
      vm_id: vm_id.to_string,
      dbus_dir: dbus_dir.to_string,
      slot_fds: FixedArray.filled(-1_i32)
    )
  end

  pub def socket_path(slot: UInt8) -> Result[String, String]
    return Err("USB slot out of range") if !usb_slot_in_range?(slot)
    Ok("#{@dbus_dir}/#{@vm_id}-usb#{slot}.sock")
  end

  pub def attach_slot!(slot: UInt8) -> Result[Unit, String]
    path = try self.socket_path(slot)
    addr = try build_usb_sockaddr_un(path)
    _ = self.detach_slot!(slot)
    fd = trusted(reason: "socket(AF_UNIX, SOCK_STREAM|SOCK_CLOEXEC, 0) for USB redir") do
      periph_libc.c_socket(POSIX_AF_UNIX, POSIX_SOCK_STREAM | POSIX_SOCK_CLOEXEC, 0_i32)
    end
    return Err("USB redir socket failed") if fd < 0_i32
    rc = trusted(reason: "connect USB redir AF_UNIX socket") do
      periph_libc.c_connect(fd, addr.as_ptr, 110_u32)
    end
    if rc != 0_i32
      trusted(reason: "close fd after USB redir connect error") do _ = periph_libc.c_close(fd) end
      return Err("USB redir connect #{path} failed")
    end
    @slot_fds[slot.to_i64] = fd
    Ok(Unit)
  end

  pub def detach_slot!(slot: UInt8) -> Bool
    return false if !usb_slot_in_range?(slot)
    fd = @slot_fds[slot.to_i64]
    if fd >= 0_i32
      @slot_fds[slot.to_i64] = -1_i32
      trusted(reason: "close detached USB redir slot fd") do _ = periph_libc.c_close(fd) end
      true
    else
      false
    end
  end

  pub def write_slot_data!(slot: UInt8, data: Bytes) -> Result[Unit, String]
    return Err("USB slot out of range") if !usb_slot_in_range?(slot)
    fd = @slot_fds[slot.to_i64]
    return Err("USB slot not attached") if fd < 0_i32
    return Ok(Unit) if data.size == 0_u64
    mut sent: Size = 0_u64
    while sent < data.size
      n = trusted(reason: "send USB redir bytes to guest Unix socket") do
        periph_libc.c_send(fd, ffi.ptr_add(data.as_ptr, sent), data.size - sent, POSIX_MSG_NOSIGNAL)
      end
      return Err("USB write failed: rc=#{n}") if n <= 0
      sent += n.to_u64
    end
    Ok(Unit)
  end

  pub def poll_slot_data!(slot: UInt8) -> Option[Array[UInt8]]
    return None if !usb_slot_in_range?(slot)
    fd = @slot_fds[slot.to_i64]
    return None if fd < 0_i32
    match sys.poll_fd(fd, sys.POLLIN, 0_i32)
    when Ok(ev)
      if (ev & sys.POLLIN) != 0_i32
        mut buf = Array[UInt8].with_capacity(16_384_u64)
        buf.resize!(16_384_u64)
        n = trusted(reason: "non-blocking recv USB redir bytes from guest Unix socket") do
          periph_libc.c_recv(fd, buf.as_mut_ptr, 16_384_u64, POSIX_MSG_DONTWAIT)
        end
        if n > 0
          mut out = Array[UInt8].with_capacity(n.to_u64)
          for i in 0...n
            out.push!(buf[i])
          end
          return Some(out)
        end
      end
    when Err(_)
      ()
    end
    None
  end

  pub def close_all!
    for slot in 0...4
      _ = self.detach_slot!(slot.to_u8)
    end
  end
end
