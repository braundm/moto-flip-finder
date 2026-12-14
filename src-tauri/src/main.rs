#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde_json::Value;
use std::io::Write;
use std::process::{Command, Stdio};

fn execute(request: Value) -> Result<Value, String> {
    let path = std::env::current_exe().map_err(|e| e.to_string())?
        .with_file_name("motoredge-engine.exe");
    let mut cmd = Command::new(path);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().map_err(|e| format!("Silnik MotorEdge: {e}"))?;
    child.stdin.take().ok_or("Brak stdin")?.write_all(request.to_string().as_bytes()).map_err(|e|e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).to_string());
    }
    serde_json::from_slice(&out.stdout).map_err(|e|e.to_string())
}

#[tauri::command]
async fn engine(request: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || execute(request)).await.map_err(|e|e.to_string())?
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![engine])
        .run(tauri::generate_context!())
        .expect("MotorEdge");
}
