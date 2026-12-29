//! Cross-platform native desktop dialog helpers (`rfd` for file/folder picking,
//! `zenity` with `kdialog` fallback on Linux for mid-session USB device redirection).

use crate::usb::{parse_vid_pid, UsbDeviceInfo, MAX_USB_SLOTS};
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UsbPickerChoice {
    Attach { vid: u16, pid: u16 },
    DetachSlot(u8),
    DetachAll,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UsbPickerRow {
    pub key: String,
    pub vid_pid: String,
    pub label: String,
    pub class_name: String,
}

pub fn parse_usb_picker_choice(raw: &str) -> Option<UsbPickerChoice> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed == "detach:all" {
        return Some(UsbPickerChoice::DetachAll);
    }
    if let Some(slot_str) = trimmed.strip_prefix("detach:") {
        return slot_str.trim().parse::<u8>().ok().map(UsbPickerChoice::DetachSlot);
    }
    if let Some(vp) = trimmed.strip_prefix("attach:") {
        return parse_vid_pid(vp)
            .ok()
            .map(|(vid, pid)| UsbPickerChoice::Attach { vid, pid });
    }
    None
}

pub(crate) fn build_usb_picker_rows(
    devices: &[UsbDeviceInfo],
    active: &[(u8, u16, u16, String)],
) -> Vec<UsbPickerRow> {
    let mut rows = Vec::new();

    for (slot, vid, pid, label) in active {
        rows.push(UsbPickerRow {
            key: format!("detach:{slot}"),
            vid_pid: format!("{vid:04x}:{pid:04x}"),
            label: format!("[ACTIVE slot {slot}] Detach: {label}"),
            class_name: "Attached".to_string(),
        });
    }

    if active.len() > 1 {
        rows.push(UsbPickerRow {
            key: "detach:all".to_string(),
            vid_pid: "-".to_string(),
            label: "Detach all active USB devices".to_string(),
            class_name: "Action".to_string(),
        });
    }

    for dev in devices {
        let is_active = active
            .iter()
            .any(|(_, v, p, _)| *v == dev.vendor_id && *p == dev.product_id);
        if is_active {
            continue;
        }
        rows.push(UsbPickerRow {
            key: format!("attach:{:04x}:{:04x}", dev.vendor_id, dev.product_id),
            vid_pid: dev.vid_pid_string(),
            label: format!("Attach: {}", dev.display_name()),
            class_name: dev.class_name().to_string(),
        });
    }

    rows
}

#[cfg(target_os = "linux")]
fn run_dialog_command(program: &str, args: &[String]) -> Result<Option<String>, std::io::Error> {
    let out = std::process::Command::new(program).args(args).output()?;
    if !out.status.success() {
        return Ok(None);
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        Ok(None)
    } else {
        Ok(Some(text))
    }
}

#[cfg(target_os = "macos")]
fn ensure_macos_main_thread() -> Result<(), String> {
    extern "C" {
        fn pthread_main_np() -> std::ffi::c_int;
    }
    // AppKit `NSOpenPanel` (used by `rfd` on macOS) aborts/panics if invoked off the main thread.
    if unsafe { pthread_main_np() } == 0 {
        log::warn!("rfd file dialog invoked off the main thread on macOS; aborting call safely");
        return Err("File dialogs must be opened on the main thread on macOS".to_string());
    }
    Ok(())
}

/// Opens a native directory picker dialog (`rfd`: XDG Desktop Portal on Linux,
/// `IFileDialog` on Windows, `NSOpenPanel` on macOS).
///
/// On macOS, `NSOpenPanel` must run on the main thread; calling from a worker
/// thread returns an `Err` safely instead of aborting.
pub fn pick_directory(title: &str) -> Result<Option<PathBuf>, String> {
    #[cfg(target_os = "macos")]
    ensure_macos_main_thread()?;
    Ok(rfd::FileDialog::new().set_title(title).pick_folder())
}

/// Opens a native file picker dialog (`rfd`: XDG Desktop Portal on Linux,
/// `IFileDialog` on Windows, `NSOpenPanel` on macOS).
///
/// On macOS, `NSOpenPanel` must run on the main thread; calling from a worker
/// thread returns an `Err` safely instead of aborting.
pub fn pick_file(title: &str) -> Result<Option<PathBuf>, String> {
    #[cfg(target_os = "macos")]
    ensure_macos_main_thread()?;
    Ok(rfd::FileDialog::new().set_title(title).pick_file())
}

/// Opens a native list/menu dialog (`zenity --list` -> `kdialog --menu` fallback on Linux)
/// allowing the user to attach a detected USB device or detach an active USB slot.
pub fn pick_usb_action(
    devices: &[UsbDeviceInfo],
    active: &[(u8, u16, u16, String)],
) -> Result<Option<UsbPickerChoice>, String> {
    let rows = build_usb_picker_rows(devices, active);
    if rows.is_empty() {
        return Ok(None);
    }

    #[cfg(target_os = "linux")]
    {
        let mut zenity_args = vec![
            "--list".to_string(),
            "--title=Infinibay Client - USB Redirection".to_string(),
            format!("--text=Select a USB device to attach or detach (up to {MAX_USB_SLOTS} slots):"),
            "--column=Action".to_string(),
            "--column=VID:PID".to_string(),
            "--column=Device".to_string(),
            "--column=Class".to_string(),
            "--hide-column=1".to_string(),
            "--print-column=1".to_string(),
            "--width=640".to_string(),
            "--height=360".to_string(),
        ];
        for row in &rows {
            zenity_args.push(row.key.clone());
            zenity_args.push(row.vid_pid.clone());
            zenity_args.push(row.label.clone());
            zenity_args.push(row.class_name.clone());
        }
        match run_dialog_command("zenity", &zenity_args) {
            Ok(opt) => return Ok(opt.and_then(|s| parse_usb_picker_choice(&s))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("zenity failed: {e}")),
        }

        let mut kdialog_args = vec![
            "--title".to_string(),
            "Infinibay Client - USB Redirection".to_string(),
            "--menu".to_string(),
            format!("Select a USB device to attach or detach (up to {MAX_USB_SLOTS} slots):"),
        ];
        for row in &rows {
            kdialog_args.push(row.key.clone());
            kdialog_args.push(format!("{} ({} - {})", row.label, row.vid_pid, row.class_name));
        }
        match run_dialog_command("kdialog", &kdialog_args) {
            Ok(opt) => Ok(opt.and_then(|s| parse_usb_picker_choice(&s))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(
                "No native USB picker found (install zenity or kdialog)".to_string(),
            ),
            Err(e) => Err(format!("kdialog failed: {e}")),
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        Err("Interactive USB picker is currently supported on Linux only".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_usb_picker_choices() {
        assert_eq!(
            parse_usb_picker_choice("attach:045e:02ea\n"),
            Some(UsbPickerChoice::Attach {
                vid: 0x045e,
                pid: 0x02ea
            })
        );
        assert_eq!(
            parse_usb_picker_choice("detach:0"),
            Some(UsbPickerChoice::DetachSlot(0))
        );
        assert_eq!(
            parse_usb_picker_choice("detach:all"),
            Some(UsbPickerChoice::DetachAll)
        );
        assert_eq!(parse_usb_picker_choice(""), None);
        assert_eq!(parse_usb_picker_choice("unknown:foo"), None);
    }

    #[test]
    fn builds_usb_picker_rows_with_active_and_available_devices() {
        let devices = vec![
            UsbDeviceInfo {
                bus: 1,
                address: 2,
                vendor_id: 0x045e,
                product_id: 0x02ea,
                device_class: 0x03,
                manufacturer: Some("Microsoft".into()),
                product: Some("Xbox Controller".into()),
            },
            UsbDeviceInfo {
                bus: 1,
                address: 3,
                vendor_id: 0x0781,
                product_id: 0x5567,
                device_class: 0x08,
                manufacturer: Some("SanDisk".into()),
                product: Some("Cruzer Blade".into()),
            },
        ];
        let active = vec![(0u8, 0x045e, 0x02ea, "Microsoft Xbox Controller".to_string())];
        let rows = build_usb_picker_rows(&devices, &active);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].key, "detach:0");
        assert!(rows[0].label.contains("Detach: Microsoft Xbox Controller"));
        assert_eq!(rows[1].key, "attach:0781:5567");
        assert!(rows[1].label.contains("Attach: SanDisk Cruzer Blade"));
    }

    #[test]
    fn picker_rows_include_detach_all_for_multiple_active_and_empty_returns_none() {
        assert_eq!(pick_usb_action(&[], &[]).unwrap(), None);
        assert_eq!(parse_usb_picker_choice("detach:abc"), None);
        assert_eq!(parse_usb_picker_choice("attach:not-hex"), None);

        let active = vec![
            (0u8, 0x045e, 0x02ea, "Dev A".to_string()),
            (1u8, 0x0781, 0x5567, "Dev B".to_string()),
        ];
        let rows = build_usb_picker_rows(&[], &active);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].key, "detach:0");
        assert_eq!(rows[1].key, "detach:1");
        assert_eq!(rows[2].key, "detach:all");
    }
}
