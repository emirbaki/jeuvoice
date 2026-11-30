//! Where the app's files live: next to the checkout in dev, next to the install
//! when installed. `detect()` sniffs the layout; `detect_from` takes explicit
//! folders so tests build fake trees.

use std::path::{Path, PathBuf};

/// Dev next to a checkout, installed from a bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeMode {
    Dev,
    Installed,
}

/// Every folder the app and the setup flow touch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimePaths {
    /// Next to the exe (the checkout root in dev, the bundle folder installed).
    pub resources: PathBuf,
    /// The app data folder (the setup marker, models, caches — never user files).
    pub data: PathBuf,
    /// Shipped presets, recipes and templates.
    pub assets: PathBuf,
    pub mode: RuntimeMode,
}

impl RuntimePaths {
    /// The marker that says this app version checked this machine.
    pub fn setup_marker(&self) -> PathBuf {
        self.data.join(".jeuvoice-ok")
    }
}

/// Sniff the layout of this process.
pub fn detect() -> RuntimePaths {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("."));
    let data = directories::ProjectDirs::from("com", "Jeu", "JeuVoice")
        .map(|d| d.data_dir().to_path_buf())
        .unwrap_or_else(std::env::temp_dir);
    detect_from(&exe, &data)
}

/// The layout for an exe at `exe` with app data at `data_dir`.
pub fn detect_from(exe: &Path, data_dir: &Path) -> RuntimePaths {
    // `<root>/target/<profile>/<exe>`: three levels up is the checkout.
    let under_target = exe.components().any(|c| c.as_os_str() == "target");
    let root = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()).map(Path::to_path_buf);
    let dev = under_target && root.as_ref().is_some_and(|r| r.join("Cargo.toml").is_file() && r.join("crates").is_dir());
    if dev {
        let root = root.unwrap();
        RuntimePaths { assets: root.join("assets"), resources: root, data: data_dir.to_path_buf(), mode: RuntimeMode::Dev }
    } else {
        let resources = installed_resources(exe);
        RuntimePaths { assets: resources.join("assets"), resources, data: data_dir.to_path_buf(), mode: RuntimeMode::Installed }
    }
}

/// The resources folder of an installed app. A macOS `.app` keeps the exe in
/// `Contents/MacOS` and the resources in `Contents/Resources`. Everywhere else
/// the resources are next to the exe.
fn installed_resources(exe: &Path) -> PathBuf {
    let dir = exe.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    if dir.file_name().is_some_and(|n| n == "MacOS") {
        if let Some(res) = dir.parent().map(|c| c.join("Resources")).filter(|r| r.is_dir()) {
            return res;
        }
    }
    dir
}

#[cfg(test)]
mod tests {
    //! Layout tests with fake trees: dev next to a checkout, installed anywhere else.

    use std::path::PathBuf;

    use super::{RuntimeMode, detect_from};

    fn debug_exe(root: &std::path::Path) -> PathBuf {
        let name = if cfg!(windows) { "jeuvoice-app.exe" } else { "jeuvoice-app" };
        root.join("target").join("debug").join(name)
    }

    fn make_checkout(root: &std::path::Path) {
        std::fs::create_dir_all(root.join("crates")).unwrap();
        std::fs::write(root.join("Cargo.toml"), b"[workspace]").unwrap();
    }

    #[test]
    fn dev_layout_points_at_the_checkout() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("ws with space");
        make_checkout(&root);
        let data = root.join("data");
        let p = detect_from(&debug_exe(&root), &data);
        assert_eq!(p.mode, RuntimeMode::Dev);
        assert_eq!(p.resources, root.clone());
        assert_eq!(p.assets, root.join("assets"));
        assert_eq!(p.data, data);
        assert_eq!(p.setup_marker(), data.join(".jeuvoice-ok"));
    }

    #[test]
    fn installed_layout_points_at_the_bundle_and_data() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("dist").join("JeuVoice").join(if cfg!(windows) { "jeuvoice-app.exe" } else { "jeuvoice-app" });
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, b"x").unwrap();
        let data = tmp.path().join("appdata");
        let p = detect_from(&exe, &data);
        assert_eq!(p.mode, RuntimeMode::Installed);
        assert_eq!(p.resources, exe.parent().unwrap());
        assert_eq!(p.assets, exe.parent().unwrap().join("assets"));
        assert_eq!(p.data, data);
    }

    #[test]
    fn macos_app_bundle_uses_contents_resources() {
        let tmp = tempfile::tempdir().unwrap();
        let contents = tmp.path().join("Çağrı Öz").join("JeuVoice.app").join("Contents");
        let exe = contents.join("MacOS").join("jeuvoice-app");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::create_dir_all(contents.join("Resources")).unwrap();
        std::fs::write(&exe, b"x").unwrap();
        let p = detect_from(&exe, &tmp.path().join("data"));
        let res = contents.join("Resources");
        assert_eq!(p.mode, RuntimeMode::Installed);
        assert_eq!(p.resources, res);
        assert_eq!(p.assets, res.join("assets"));
    }

    #[test]
    fn a_macos_folder_without_resources_stays_next_to_the_exe() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("MacOS").join("jeuvoice-app");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, b"x").unwrap();
        let p = detect_from(&exe, &tmp.path().join("data"));
        assert_eq!(p.resources, exe.parent().unwrap());
    }

    #[test]
    fn a_target_exe_outside_a_checkout_is_not_dev() {
        let tmp = tempfile::tempdir().unwrap();
        let p = detect_from(&debug_exe(tmp.path()), &tmp.path().join("data"));
        assert_eq!(p.mode, RuntimeMode::Installed, "the checkout makes dev mode, not the folder name");
    }
}
