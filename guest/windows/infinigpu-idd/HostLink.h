// HostLink — the handoff from the IddCx (user-mode) display driver to the KMDF companion
// that owns the infinigpu PCI device. A captured desktop frame (tightly-packed BGRA,
// top-down) is submitted here; the companion copies it into the device's scanout
// framebuffer and issues a DISPLAY_SCANOUT command (see crates/infinigpu-abi and
// guest/linux/infinigpu.c — the Windows side speaks the same wire contract).
//
// ⚠ VALIDATE ON WINDOWS — not compiled. The companion (infinigpu-kmdf) is not written yet,
// so only StubHostLink is functional (it proves the IddCx capture loop runs end-to-end
// without a companion). RealHostLink is the shape the companion IOCTL should take.
#pragma once

#include <windows.h>
#include <cstdint>
#include <cstring>
#include <vector>

class HostLink {
public:
    virtual ~HostLink() = default;
    // Submit one captured frame: `bgra` is `pitch * height` bytes, rows top-down, each
    // pixel B,G,R,A. Returns false on a link error (the caller may drop the frame).
    virtual bool SubmitFrame(const uint8_t* bgra, uint32_t width, uint32_t height, uint32_t pitch) = 0;
};

// Bring-up stub: accepts and DROPS every frame, reporting success. Lets the IddCx pipeline be brought
// up and observed (frame counter / timing) before the KMDF companion exists.
//
// NOT IN THE SHIPPING BUILD, and never selected automatically. A link that swallows frames while
// returning true is indistinguishable from a working one at every layer above it: the display driver
// enumerates, the desktop composites, the capture loop runs at full rate, every call succeeds — and the
// remote console is black, with nothing anywhere saying why. Substituting this for a missing companion
// turned "the companion is not installed" into "the GPU console is broken", which is a far more
// expensive thing to debug. Opening the companion is now a hard precondition (see Driver.cpp).
#ifdef INFINIGPU_IDD_ALLOW_STUB
class StubHostLink : public HostLink {
public:
    bool SubmitFrame(const uint8_t*, uint32_t, uint32_t, uint32_t) override { return true; }
};
#endif

// The private device interface the KMDF companion should expose.
#define INFINIGPU_COMPANION_SYMLINK L"\\\\.\\infinigpu"
#define IOCTL_INFINIGPU_SUBMIT_FRAME \
    CTL_CODE(FILE_DEVICE_UNKNOWN, 0x800, METHOD_IN_DIRECT, FILE_WRITE_ACCESS)

// Header prepended to the frame bytes in the IOCTL input buffer. `format` matches
// infinigpu_abi::wire::format (BGRA/XRGB default) so the host reads the pixels correctly.
#pragma pack(push, 1)
struct InfinigpuFrameHeader {
    uint32_t width;
    uint32_t height;
    uint32_t pitch;
    uint32_t format;
};
#pragma pack(pop)

// Real link to the KMDF companion via IOCTL_INFINIGPU_SUBMIT_FRAME. ⚠ needs the companion.
class RealHostLink : public HostLink {
public:
    RealHostLink() {
        m_device = CreateFileW(INFINIGPU_COMPANION_SYMLINK, GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    ~RealHostLink() override {
        if (m_device != INVALID_HANDLE_VALUE) CloseHandle(m_device);
    }
    bool ok() const { return m_device != INVALID_HANDLE_VALUE; }

    bool SubmitFrame(const uint8_t* bgra, uint32_t width, uint32_t height, uint32_t pitch) override {
        if (m_device == INVALID_HANDLE_VALUE || bgra == nullptr) return false;
        // Input buffer = [header][pixels]. METHOD_IN_DIRECT would normally use an MDL for
        // the pixels; kept simple here (a real companion may prefer a shared section for
        // zero-copy of a full-screen frame). ⚠ tune for your companion.
        //
        // 64-BIT byte count: `pitch * height` in 32 bits wraps at 4 GiB, and pitch comes from
        // D3D11's staging row pitch — a value this code does not choose. A wrapped count would
        // resize the buffer SHORT and then memcpy the full frame into it. The IOCTL's length is a
        // DWORD, so anything that does not fit is refused rather than truncated.
        const uint64_t bytes = static_cast<uint64_t>(pitch) * static_cast<uint64_t>(height);
        const uint64_t total = bytes + sizeof(InfinigpuFrameHeader);
        if (bytes == 0 || total > MAXDWORD) return false;

        InfinigpuFrameHeader hdr{ width, height, pitch, /*BGRA*/ 0 };
        // Two writes would need FILE_FLAG_OVERLAPPED plumbing; instead pack into one buffer.
        // Kept across frames and only ever GROWN: at 1080p this is an 8 MiB allocation, and
        // resizing it per frame is the map/fault/free cycle the server side of this repo already
        // measured as the source of tens-of-milliseconds outliers.
        static thread_local std::vector<uint8_t> buf;
        const size_t need = static_cast<size_t>(total);
        if (buf.size() < need) buf.resize(need);
        memcpy(buf.data(), &hdr, sizeof(hdr));
        memcpy(buf.data() + sizeof(hdr), bgra, static_cast<size_t>(bytes));
        DWORD returned = 0;
        return DeviceIoControl(m_device, IOCTL_INFINIGPU_SUBMIT_FRAME, buf.data(),
                               static_cast<DWORD>(need), nullptr, 0, &returned, nullptr) != FALSE;
    }

private:
    HANDLE m_device = INVALID_HANDLE_VALUE;
};
