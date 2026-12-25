//! RAGFlow desktop shell.
//!
//! The Go engine serves the embedded frontend on loopback. On Linux the
//! engine also serves the harness bridge and publishes its URL once both
//! services are listening. The shell owns the engine's stdin pipe.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};

/// How long the shell waits for the engine to publish its UI URL. First run has
/// to migrate the store and start the in-process backends, so this is generous.
const READY_TIMEOUT: Duration = Duration::from_secs(60);

/// CREATE_NO_WINDOW: start a console-subsystem child without giving it a console
/// window. Windows has no userland equivalent of "run this quietly" for a
/// console binary, so the flag is spelled out here rather than pulled in from a
/// crate for one constant.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Owns the sidecar process so the exit handler can stop it.
struct Sidecar(Arc<Mutex<Option<Child>>>);

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            // One file, read here and written by the engine's settings page, says
            // where the working directory is. It has to be seeded before the
            // first start so an existing installation keeps the data it already
            // has instead of silently starting empty somewhere else.
            // A missing config directory must not stop the app: the shell then
            // runs without a settings file and the engine uses its default.
            let settings_file = settings_path(app.handle()).ok();
            if let Some(path) = settings_file.as_deref() {
                if let Err(err) = seed_settings(app.handle(), path) {
                    eprintln!("could not seed {}: {err}", path.display());
                }
            }
            let data_dir = data_dir(app.handle(), settings_file.as_deref())?;
            // A saved working directory can disappear (an external disk that is
            // not mounted). Start in the default instead of failing with no
            // window in which to correct the setting.
            let data_dir = match std::fs::create_dir_all(&data_dir) {
                Ok(()) => data_dir,
                Err(err) => {
                    let fallback = default_data_dir(app.handle())?;
                    std::fs::create_dir_all(&fallback)?;
                    eprintln!(
                        "working directory {} is unusable ({err}); falling back to {}",
                        data_dir.display(),
                        fallback.display()
                    );
                    fallback
                }
            };
            let ready_file = ready_file(app.handle())?;
            // A leftover file from a previous run would be read as this run's URL.
            let _ = std::fs::remove_file(&ready_file);

            let child = Arc::new(Mutex::new(Some(spawn_sidecar(
                app.handle(),
                &data_dir,
                settings_file.as_deref(),
                &ready_file,
            )?)));
            app.manage(Sidecar(child.clone()));

            let product_origin = Arc::new(Mutex::new(None::<tauri::Url>));
            let window_origin = product_origin.clone();
            let window_handle = app.handle().clone();
            let window_number = AtomicU64::new(0);
            // The window exists before the engine is ready, showing the bundled
            // placeholder; it is then redirected to the app's own origin.
            let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title(&app.package_info().name)
                .inner_size(1280.0, 840.0)
                .min_inner_size(960.0, 640.0)
                .on_new_window(move |url, _| {
                    let allowed = window_origin.lock().ok().and_then(|origin| origin.clone());
                    if allowed.is_some_and(|origin| origin.origin() == url.origin()) {
                        let handle = window_handle.clone();
                        let label = format!("product-{}", window_number.fetch_add(1, Ordering::Relaxed));
                        // Creating a WebView in its event callback can block the opener.
                        std::thread::spawn(move || {
                            if let Err(error) = WebviewWindowBuilder::new(
                                &handle, label, WebviewUrl::External(url),
                            )
                            .title("RAGFlow")
                            .inner_size(1280.0, 840.0)
                            .min_inner_size(960.0, 640.0)
                            .build() {
                                eprintln!("ragflow: could not open product window: {error}");
                            }
                        });
                    }
                    tauri::webview::NewWindowResponse::Deny
                })
                .build()?;

            let handle = app.handle().clone();
            std::thread::spawn(move || {
                let running = || {
                    let Ok(mut guard) = child.lock() else { return false };
                    if guard.as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None))) {
                        return true;
                    }
                    if let Some(mut child) = guard.take() {
                        kill_sidecar(&mut child);
                    }
                    false
                };
                let url = wait_for_url(&ready_file, READY_TIMEOUT, running);
                let _ = std::fs::remove_file(&ready_file);
                let Some(mut url) = url else {
                    let _ = window.eval(
                        "document.querySelector('h1').textContent = 'Could not start RAGFlow';
                         document.querySelector('p').textContent = 'Check for another open instance or see engine.log.';
                         document.querySelector('.slow').remove();",
                    );
                    return;
                };
                if let Ok(mut origin) = product_origin.lock() {
                    *origin = url.parse().ok();
                }
                if cfg!(target_os = "linux") {
                    url.push_str("harness-demo");
                }
                if let Err(err) = window.eval(format!("window.location.replace({url:?});")) {
                    eprintln!("ragflow: could not open {url}: {err}");
                }
                loop {
                    std::thread::sleep(Duration::from_secs(2));
                    if !running() {
                        handle.exit(1);
                        return;
                    }
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("build the RAGFlow window")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                if let Some(state) = app.try_state::<Sidecar>() {
                    if let Ok(mut guard) = state.0.lock() {
                        if let Some(mut child) = guard.take() {
                            if child.stdin.take().is_some() {
                                let deadline = Instant::now() + Duration::from_secs(40);
                                while Instant::now() < deadline {
                                    if let Ok(Some(_)) = child.try_wait() {
                                        break;
                                    }
                                    std::thread::sleep(Duration::from_millis(50));
                                }
                            }
                            kill_sidecar(&mut child);
                        }
                    }
                }
            }
        });
}

fn kill_sidecar(child: &mut Child) {
    #[cfg(target_os = "linux")]
    {
        // The engine and its descendants share a private process group.
        let _ = Command::new("kill")
            .args(["-KILL", "--", &format!("-{}", child.id())])
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn default_data_dir(app: &tauri::AppHandle) -> Result<PathBuf, Box<dyn std::error::Error>> {
    if cfg!(target_os = "linux") {
        return Ok(app.path().app_local_data_dir()?.join("data"));
    }
    Ok(app.path().home_dir()?.join(".ragflow"))
}

/// settings_path is the file the working-directory setting lives in. The Go
/// engine derives the same path from `os.UserConfigDir()`, and the shell passes
/// it with `--settings-file`, so both halves write and read one file without
/// duplicating the platform rules.
fn settings_path(app: &tauri::AppHandle) -> Result<PathBuf, Box<dyn std::error::Error>> {
    if cfg!(target_os = "linux") {
        return Ok(app.path().app_config_dir()?.join("settings.json"));
    }
    Ok(app
        .path()
        .config_dir()?
        .join("ragflow-desktop")
        .join("settings.json"))
}

/// settings_data_dir reads `data_dir` from the settings file. A missing file, a
/// malformed file or an empty value all mean "nothing chosen yet".
fn settings_data_dir(path: &Path) -> Option<PathBuf> {
    let raw = std::fs::read_to_string(path).ok()?;
    let value: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let dir = value.get("data_dir")?.as_str()?.trim();
    if dir.is_empty() {
        return None;
    }
    Some(PathBuf::from(dir))
}

/// write_settings replaces the file through a temporary one, so a crash cannot
/// leave a half-written setting that the next start would refuse to parse.
fn write_settings(path: &Path, data_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let body = serde_json::json!({ "data_dir": data_dir.to_string_lossy() });
    let temp = path.with_extension("json.tmp");
    std::fs::write(&temp, serde_json::to_vec_pretty(&body)?)?;
    std::fs::rename(&temp, path)?;
    Ok(())
}

/// seed_settings writes the initial choice once. An installation that already
/// has data in the platform application-data directory keeps using it: moving a
/// user's index on upgrade would look like data loss. A fresh install uses the platform default.
fn seed_settings(app: &tauri::AppHandle, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if path.is_file() {
        return Ok(());
    }
    let legacy = app.path().app_local_data_dir()?.join("data");
    let chosen = if legacy.join("metadata.db").is_file() {
        legacy
    } else {
        default_data_dir(app)?
    };
    write_settings(path, &chosen)
}

/// data_dir is the engine's root: `RAGFLOW_DATA_DIR` first (a development
/// override), then the working directory saved in the settings file, then
/// the platform default.
fn data_dir(
    app: &tauri::AppHandle,
    settings_file: Option<&Path>,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    if let Ok(dir) = std::env::var("RAGFLOW_DATA_DIR") {
        if !dir.trim().is_empty() {
            return Ok(PathBuf::from(dir));
        }
    }
    if let Some(path) = settings_file {
        if let Some(dir) = settings_data_dir(path) {
            return Ok(dir);
        }
    }
    default_data_dir(app)
}

fn ready_file(app: &tauri::AppHandle) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let dir = app.path().app_cache_dir()?;
    std::fs::create_dir_all(&dir)?;
    Ok(dir.join(format!("ui-ready-{}.json", std::process::id())))
}

/// The sidecar is bundled as a resource next to the shell (`binaries/` inside
/// the macOS bundle's Resources, the resource dir on Windows and Linux).
/// `RAGFLOW_SIDECAR` points the shell at a locally built binary during
/// development.
fn spawn_sidecar(
    app: &tauri::AppHandle,
    data_dir: &Path,
    settings_file: Option<&Path>,
    ready_file: &Path,
) -> Result<Child, Box<dyn std::error::Error>> {
    let exe = sidecar_path(app)?;
    let log = app.path().app_log_dir()?;
    std::fs::create_dir_all(&log)?;
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log.join("engine.log"))?;

    let resources = app.path().resource_dir()?;
    let mut command = if cfg!(target_os = "linux") {
        let mut engine = Command::new("flock");
        engine
            .args(["-n", "-F"])
            .arg(ready_file.with_file_name("desktop.lock"))
            .arg(&exe)
            .arg("--ui-ready-file")
            .arg(ready_file)
            .env("RAGFLOW_DESKTOP_HARNESS", "1")
            .env(
                "RAGFLOW_HARNESS_VERSION",
                app.package_info().version.to_string(),
            )
            .stdin(Stdio::piped());
        if std::env::var_os("RAGFLOW_HARNESS_RES").is_none() {
            engine.env(
                "RAGFLOW_HARNESS_RES",
                resources.join("binaries/harness-res"),
            );
        }
        engine
    } else {
        let mut engine = Command::new(&exe);
        engine
            .arg("--ui-ready-file")
            .arg(ready_file)
            .stdin(Stdio::null());
        engine
    };
    command.arg("--ui").arg("--data-dir").arg(data_dir);
    if let Some(path) = settings_file {
        command.arg("--settings-file").arg(path);
    }
    command
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log));

    // A window launched from Finder starts in "/": nothing can be written there,
    // and the engine's cwd-relative defaults (its `logs` directory among them)
    // have no home. Run it from the data directory instead.
    command.current_dir(data_dir);

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }

    // The engine is a console-subsystem binary. Launched from this GUI-subsystem
    // shell it would otherwise get a console window of its own — and closing that
    // console kills the engine, which the shell treats as "the app is gone".
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }

    // The analyzer dictionaries and the configuration directory ship as
    // resources. Say where they are rather than let the engine guess: on Windows
    // and Linux the binary and the resources live in different directories, so
    // its executable-relative lookup cannot find them.
    for (key, dir) in [
        ("MODEL_ASSETS_DIR", resources.join("deps")),
        ("RAGFLOW_DICT_PATH", resources.join("resource")),
        ("RAGFLOW_CONF_DIR", resources.join("conf")),
        ("DEEPDOC_MODEL_DIR", resources.join("deepdoc")),
    ] {
        if dir.is_dir() {
            command.env(key, dir);
        }
    }

    let child = command
        .spawn()
        .map_err(|err| format!("start {}: {err}", exe.display()))?;
    Ok(child)
}

fn sidecar_path(app: &tauri::AppHandle) -> Result<PathBuf, Box<dyn std::error::Error>> {
    if let Ok(path) = std::env::var("RAGFLOW_SIDECAR") {
        if !path.is_empty() {
            return Ok(PathBuf::from(path));
        }
    }
    let resources = app.path().resource_dir()?;
    let names: [&str; 2] = if cfg!(windows) {
        ["binaries/ragflow-desktop.exe", "binaries/ragflow-desktop"]
    } else {
        ["binaries/ragflow-desktop", "binaries/ragflow-desktop.exe"]
    };
    for name in names {
        let candidate = resources.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "the engine binary is missing from {}; rebuild the app, or set RAGFLOW_SIDECAR",
        resources.display()
    )
    .into())
}

/// Poll the ready file. The writer publishes it with a temp-and-rename, but a
/// torn read would only cost one poll, so a parse failure is simply retried.
fn wait_for_url(
    ready_file: &Path,
    timeout: Duration,
    running: impl Fn() -> bool,
) -> Option<String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline && running() {
        if let Ok(raw) = std::fs::read(ready_file) {
            if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&raw) {
                if let Some(url) = value.get("url").and_then(|v| v.as_str()) {
                    if url.starts_with("http://127.0.0.1:") {
                        return Some(url.to_string());
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    None
}
