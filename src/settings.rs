use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// What the user sets in the settings panel, kept as JSON in the data folder.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Settings {
    /// Folder with the GGUF models; each model's pack and plans go to
    /// `.hotset/<model>` in it, on the same drive the experts stream from.
    pub models_dir: PathBuf,
    /// Folder with `hotset`, `hotset-server` and `hotset-generate`; empty
    /// looks next to this program, then on PATH.
    pub bin_dir: PathBuf,
    /// Memory the model runs in, e.g. `8G`; empty takes what is free.
    pub memory: String,
    /// Tokens of context the server keeps per request.
    pub context: u32,
    /// Port of the OpenAI-compatible API, the same for every model.
    pub api_port: u16,
    /// Serve the API to other machines, with a key; off keeps it on this one.
    pub lan: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            models_dir: data_dir().join("models"),
            bin_dir: PathBuf::new(),
            memory: String::new(),
            context: 8192,
            api_port: 8080,
            lan: false,
        }
    }
}

impl Settings {
    /// Reads the settings file, or the defaults when there is none yet.
    pub fn load(path: &Path) -> Result<Self, String> {
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    /// Writes the settings file, creating its folder.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = serde_json::to_string_pretty(self).expect("settings serialize");
        path.parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(path, text + "\n"))
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Refuses values `hotset auto` and the server would reject later.
    pub fn check(&self) -> Result<(), String> {
        if self.models_dir.as_os_str().is_empty() {
            return Err("choose a models folder".into());
        }
        if self.context < 256 {
            return Err("context must be at least 256 tokens".into());
        }
        if self.api_port == 0 {
            return Err("choose an API port".into());
        }
        let m = self.memory.trim();
        let digits = m.trim_end_matches(['K', 'M', 'G', 'T', 'k', 'm', 'g', 't']);
        let number =
            digits.parse::<f64>().is_ok() && digits.chars().all(|c| c.is_ascii_digit() || c == '.');
        if !m.is_empty() && !number {
            return Err(format!(
                "memory `{m}`: give a size such as 8G, or leave it empty"
            ));
        }
        Ok(())
    }

    /// Path of a hotset program: in `bin_dir` or next to this program when
    /// it is there, else its bare name for PATH.
    pub fn program(&self, name: &str) -> PathBuf {
        let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
        let beside = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf));
        [Some(self.bin_dir.clone()), beside]
            .into_iter()
            .flatten()
            .filter(|dir| !dir.as_os_str().is_empty())
            .map(|dir| dir.join(&file))
            .find(|path| path.is_file())
            .unwrap_or_else(|| file.into())
    }
}

/// Writes a secret that only this user may read.
pub fn write_private(path: &Path, text: &str) -> Result<(), String> {
    use std::io::Write;
    let fail = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut options = std::fs::File::options();
    options.write(true).create(true).truncate(true);
    // Windows keeps the per-user data folder private to its user already.
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        options.mode(0o600);
        // `mode` applies to new files only.
        if path.exists() {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).map_err(fail)?;
        }
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(fail)?;
    }
    options
        .open(path)
        .and_then(|mut f| f.write_all(text.as_bytes()))
        .map_err(fail)
}

/// The per-user data folder of this program.
pub fn data_dir() -> PathBuf {
    let var = |name| std::env::var_os(name).map(PathBuf::from);
    let home = var("HOME").unwrap_or_default();
    if cfg!(windows) {
        var("LOCALAPPDATA").unwrap_or(home).join("hotset-studio")
    } else if cfg!(target_os = "macos") {
        home.join("Library/Application Support/hotset-studio")
    } else {
        var("XDG_DATA_HOME")
            .unwrap_or_else(|| home.join(".local/share"))
            .join("hotset-studio")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_accepts_sizes_and_empty_memory_and_refuses_words() {
        let mut s = Settings::default();
        for ok in ["", "8G", "7.5G", "4096M"] {
            s.memory = ok.into();
            assert_eq!(s.check(), Ok(()), "{ok}");
        }
        for bad in ["G", "lots", "8 GB", "infG", "1e3G"] {
            s.memory = bad.into();
            assert!(s.check().is_err(), "{bad}");
        }
    }

    #[test]
    fn missing_settings_file_gives_defaults_and_saved_ones_read_back() {
        let dir = std::env::temp_dir().join(format!("hotset-studio-{}", std::process::id()));
        let path = dir.join("settings.json");
        assert_eq!(Settings::load(&path), Ok(Settings::default()));
        let s = Settings {
            memory: "8G".into(),
            ..Settings::default()
        };
        s.save(&path).unwrap();
        assert_eq!(Settings::load(&path), Ok(s));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn secrets_are_written_for_the_owner_only_also_over_an_open_file() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("hotset-studio-key-{}", std::process::id()));
        let path = dir.join("api-key");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, "old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_private(&path, "new").unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
