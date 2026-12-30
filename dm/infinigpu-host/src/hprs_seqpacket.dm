# InfiniGPU Host — Low-Level POSIX `AF_UNIX` `SOCK_SEQPACKET` + `SCM_RIGHTS` Transport
# Owns:    `SO_PEERCRED` peer auth, aligned `cmsghdr` FD passing/extraction (`CMSG_OFF_*`), and `SOCK_SEQPACKET` I/O.
# Flow:    capture_bridge (HPRS server/client) -> hprs_seqpacket -> Linux AF_UNIX SEQPACKET + SCM_RIGHTS syscalls
# Failure: Rejects unauthorized UID peers & invalid socket paths via `Err`; closes partial FDs cleanly.
# Debug:   INFINIGPU_DEBUG=hprs; all `cmsghdr` and `sockaddr_un` offsets are named `const`s (0 raw magic numbers).

module InfiniGpuHostHprsSeqpacket

import std.core.endian as endian
import std.os.ffi as ffi

pub const POSIX_AF_UNIX: Int32 = 1_i32
pub const POSIX_SOCK_SEQPACKET: Int32 = 5_i32
pub const POSIX_SOCK_NONBLOCK: Int32 = 2048_i32
pub const POSIX_SOCK_CLOEXEC: Int32 = 524_288_i32
pub const POSIX_SOL_SOCKET: Int32 = 1_i32
pub const POSIX_SO_PEERCRED: Int32 = 17_i32
pub const POSIX_SCM_RIGHTS: Int32 = 1_i32
pub const POSIX_MSG_NOSIGNAL: Int32 = 16_384_i32
pub const POSIX_MSG_CMSG_CLOEXEC: Int32 = 1_073_741_824_i32

# Named Linux LP64 `cmsghdr` & `sockaddr_un` layout offsets
const SOCKADDR_UN_LEN: UInt32 = 110_u32
const SOCKADDR_UN_OFF_FAMILY: UInt64 = 0_u64
const SOCKADDR_UN_OFF_PATH: Int64 = 2
const CMSG_HDR_LEN: UInt64 = 16_u64
const CMSG_BUF_MAX: UInt64 = 128_u64
const CMSG_OFF_LEN: UInt64 = 0_u64
const CMSG_OFF_LEVEL: UInt64 = 8_u64
const CMSG_OFF_TYPE: UInt64 = 12_u64
const CMSG_OFF_DATA: UInt64 = 16_u64
const CMSG_FD_SIZE: UInt64 = 4_u64
const CMSG_SINGLE_FD_LEN: UInt64 = 20_u64
const CMSG_SINGLE_FD_SPACE: UInt64 = 24_u64

#[repr(C)]
struct SeqIovec
  iov_base: RawPtr
  iov_len: Size
end

#[repr(C)]
struct SeqMsghdr
  msg_name: RawPtr
  msg_namelen: UInt32
  _pad_namelen: UInt32
  msg_iov: RawPtr
  msg_iovlen: Size
  msg_control: RawPtr
  msg_controllen: Size
  msg_flags: Int32
  _pad_flags: Int32
end

extern_spec("seq_libc")
  def c_socket(domain: Int32, stype: Int32, protocol: Int32) -> Int32 as "socket"
  def c_bind(fd: Int32, addr: RawPtr, addrlen: UInt32) -> Int32 as "bind"
  def c_chmod(path: ffi.CStr, mode: UInt32) -> Int32 as "chmod"
  def c_listen(fd: Int32, backlog: Int32) -> Int32 as "listen"
  def c_accept4(fd: Int32, addr: RawPtr, addrlen: RawPtr, flags: Int32) -> Int32 as "accept4"
  def c_connect(fd: Int32, addr: RawPtr, addrlen: UInt32) -> Int32 as "connect"
  def c_getsockopt(fd: Int32, level: Int32, optname: Int32, optval: RawPtr, optlen: RawPtr) -> Int32 as "getsockopt"
  def c_geteuid -> UInt32 as "geteuid"
  def c_send(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "send"
  def c_sendmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "sendmsg"
  def c_recvmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "recvmsg"
  def c_close(fd: Int32) -> Int32 as "close"
  def c_unlink(path: ffi.CStr) -> Int32 as "unlink"
end

def cmsg_align_8_local(n: UInt64) -> UInt64
  rem = n % 8_u64
  if rem == 0_u64 then n else n + (8_u64 - rem) end
end

def build_sockaddr_un(path: StrView) -> Result[Array[UInt8], String]
  n = path.byte_len
  return Err("AF_UNIX path empty or >= 108 bytes") if n == 0 || n >= 108
  mut addr = Array[UInt8].with_capacity(SOCKADDR_UN_LEN.to_u64)
  addr.resize!(SOCKADDR_UN_LEN.to_u64)
  fam = endian.write_le_u16(POSIX_AF_UNIX.to_u16)
  addr[SOCKADDR_UN_OFF_FAMILY.to_i64] = fam[0]
  addr[SOCKADDR_UN_OFF_FAMILY.to_i64 + 1] = fam[1]
  for i in 0...n
    addr[SOCKADDR_UN_OFF_PATH + i] = path[i]
  end
  Ok(addr)
end

pub def seqpacket_bind_unix(path: StrView) -> Result[Int32, String]
  addr = try build_sockaddr_un(path)
  owned = path.to_string
  trusted(reason: "unlink stale Unix socket path before bind") do _ = seq_libc.c_unlink(owned.as_cstr) end
  fd = trusted(reason: "socket(AF_UNIX, SOCK_SEQPACKET|SOCK_CLOEXEC|SOCK_NONBLOCK, 0)") do
    seq_libc.c_socket(POSIX_AF_UNIX, POSIX_SOCK_SEQPACKET | POSIX_SOCK_CLOEXEC | POSIX_SOCK_NONBLOCK, 0_i32)
  end
  return Err("socket(SOCK_SEQPACKET) failed") if fd < 0_i32
  rc_b = trusted(reason: "bind SOCK_SEQPACKET to validated 110B sockaddr_un") do
    seq_libc.c_bind(fd, addr.as_ptr, SOCKADDR_UN_LEN)
  end
  if rc_b != 0_i32
    trusted(reason: "close fd after bind error") do _ = seq_libc.c_close(fd) end
    return Err("bind(#{owned}) failed")
  end
  trusted(reason: "chmod 0660 on HPRS socket") do _ = seq_libc.c_chmod(owned.as_cstr, 432_u32) end
  rc_l = trusted(reason: "listen on bound SOCK_SEQPACKET fd") do seq_libc.c_listen(fd, 16_i32) end
  if rc_l != 0_i32
    trusted(reason: "close fd after listen error") do _ = seq_libc.c_close(fd) end
    return Err("listen(#{owned}) failed")
  end
  Ok(fd)
end

pub def seqpacket_accept_verified(listen_fd: Int32) -> Option[Int32]
  return None if listen_fd < 0_i32
  cfd = trusted(reason: "non-blocking accept4 on HPRS listener") do
    seq_libc.c_accept4(listen_fd, Ffi.null, Ffi.null, POSIX_SOCK_CLOEXEC | POSIX_SOCK_NONBLOCK)
  end
  return None if cfd < 0_i32
  mut cred: FixedArray[UInt32, 3] = FixedArray.filled(0xFFFF_FFFF_u32)
  mut clen: FixedArray[UInt32, 1] = FixedArray.filled(12_u32)
  rc = trusted(reason: "getsockopt(SO_PEERCRED) writes 12B ucred into stack array") do
    seq_libc.c_getsockopt(cfd, POSIX_SOL_SOCKET, POSIX_SO_PEERCRED, cred.as_mut_ptr, clen.as_mut_ptr)
  end
  my_uid = trusted(reason: "geteuid returns current effective uid") do seq_libc.c_geteuid end
  if rc != 0_i32 || (cred[1] != 0_u32 && cred[1] != my_uid)
    trusted(reason: "close unauthorized SO_PEERCRED peer") do _ = seq_libc.c_close(cfd) end
    return None
  end
  Some(cfd)
end

pub def seqpacket_recv_with_fds(sock_fd: Int32, max_bytes: UInt64) -> Result[(Array[UInt8], Array[Int32]), String]
  return Err("invalid fd") if sock_fd < 0_i32
  mut buf = Array[UInt8].with_capacity(max_bytes)
  buf.resize!(max_bytes)
  mut cmsg: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
  mut iov = SeqIovec.new(iov_base: buf.as_mut_ptr, iov_len: max_bytes)
  mut hdr = SeqMsghdr.new(
    msg_name: Ffi.null, msg_namelen: 0_u32, _pad_namelen: 0_u32,
    msg_iov: Mem.addr_of(mut iov), msg_iovlen: 1_u64,
    msg_control: cmsg.as_mut_ptr, msg_controllen: CMSG_BUF_MAX,
    msg_flags: 0_i32, _pad_flags: 0_i32
  )
  n = trusted(reason: "recvmsg(MSG_CMSG_CLOEXEC) into sized buf and 128B aligned cmsg buffer") do
    seq_libc.c_recvmsg(sock_fd, Mem.addr_of(mut hdr), POSIX_MSG_CMSG_CLOEXEC)
  end
  return Err("recvmsg failed or closed: n=#{n}") if n <= 0

  mut out = Array[UInt8].with_capacity(n.to_u64)
  for i in 0...n
    out.push!(buf[i])
  end
  mut fds = Array[Int32].new
  ctl_len = hdr.msg_controllen
  if ctl_len >= CMSG_HDR_LEN && ctl_len <= CMSG_BUF_MAX
    mut c_off: UInt64 = 0_u64
    while c_off + CMSG_HDR_LEN <= ctl_len
      clen = trusted(reason: "read cmsghdr.cmsg_len within ctl_len") do ffi.read_u64(cmsg.as_ptr, c_off + CMSG_OFF_LEN) end
      clevel = trusted(reason: "read cmsghdr.cmsg_level") do ffi.read_u32(cmsg.as_ptr, c_off + CMSG_OFF_LEVEL).to_i32 end
      ctype = trusted(reason: "read cmsghdr.cmsg_type") do ffi.read_u32(cmsg.as_ptr, c_off + CMSG_OFF_TYPE).to_i32 end
      break if clen < CMSG_HDR_LEN || c_off + clen > ctl_len
      if clevel == POSIX_SOL_SOCKET && ctype == POSIX_SCM_RIGHTS
        nfds = (clen - CMSG_HDR_LEN) / CMSG_FD_SIZE
        for fi in 0...nfds.to_i64
          rfd = trusted(reason: "read SCM_RIGHTS fd within cmsg payload") do
            ffi.read_u32(cmsg.as_ptr, c_off + CMSG_OFF_DATA + fi.to_u64 * CMSG_FD_SIZE).to_i32
          end
          fds.push!(rfd)
        end
      end
      step = cmsg_align_8_local(clen)
      break if step == 0_u64
      c_off += step
    end
  end
  Ok((out, fds))
end

pub def seqpacket_connect_unix(sock_path: StrView) -> Result[Int32, String]
  addr = try build_sockaddr_un(sock_path)
  fd = trusted(reason: "socket(AF_UNIX, SOCK_SEQPACKET|SOCK_CLOEXEC, 0)") do
    seq_libc.c_socket(POSIX_AF_UNIX, POSIX_SOCK_SEQPACKET | POSIX_SOCK_CLOEXEC, 0_i32)
  end
  return Err("socket failed") if fd < 0_i32
  rc = trusted(reason: "connect SOCK_SEQPACKET to validated sockaddr_un") do
    seq_libc.c_connect(fd, addr.as_ptr, SOCKADDR_UN_LEN)
  end
  if rc != 0_i32
    trusted(reason: "close fd after connect failure") do _ = seq_libc.c_close(fd) end
    return Err("HPRS connect failed")
  end
  Ok(fd)
end

pub def seqpacket_send_with_fd(sock_fd: Int32, payload: Bytes, opt_fd: Option[Int32]) -> Result[Int64, String]
  n = match opt_fd
  when Some(pass_fd)
    mut cmsg: FixedArray[UInt64, 4] = FixedArray.filled(0_u64)
    trusted(reason: "populate 24B SCM_RIGHTS cmsghdr for 1 fd") do
      ffi.write_u64!(cmsg.as_mut_ptr, CMSG_OFF_LEN, CMSG_SINGLE_FD_LEN)
      ffi.write_u32!(cmsg.as_mut_ptr, CMSG_OFF_LEVEL, POSIX_SOL_SOCKET.to_u32)
      ffi.write_u32!(cmsg.as_mut_ptr, CMSG_OFF_TYPE, POSIX_SCM_RIGHTS.to_u32)
      ffi.write_u32!(cmsg.as_mut_ptr, CMSG_OFF_DATA, pass_fd.to_u32)
    end
    mut iov = SeqIovec.new(iov_base: payload.as_ptr, iov_len: payload.size)
    mut hdr = SeqMsghdr.new(
      msg_name: Ffi.null, msg_namelen: 0_u32, _pad_namelen: 0_u32,
      msg_iov: Mem.addr_of(mut iov), msg_iovlen: 1_u64,
      msg_control: cmsg.as_mut_ptr, msg_controllen: CMSG_SINGLE_FD_SPACE,
      msg_flags: 0_i32, _pad_flags: 0_i32
    )
    trusted(reason: "sendmsg HPRS packet with 1 SCM_RIGHTS fd") do
      seq_libc.c_sendmsg(sock_fd, Mem.addr_of(mut hdr), POSIX_MSG_NOSIGNAL)
    end
  when None
    trusted(reason: "send HPRS packet without fds") do
      seq_libc.c_send(sock_fd, payload.as_ptr, payload.size, POSIX_MSG_NOSIGNAL)
    end
  end
  if n >= 0 then Ok(n) else Err("HPRS send failed: rc=#{n}") end
end
