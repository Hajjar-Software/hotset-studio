//! The tested catalog and the models in the models folder.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::hf;

/// A model hotset was tested with, offered for download.
#[derive(Serialize)]
pub struct Entry {
    pub name: &'static str,
    pub repo: &'static str,
    pub files: &'static [&'static str],
    pub size: u64,
    pub note: &'static str,
}

/// Sizes as the Hugging Face API listed them on 2026-12-22.
pub const CATALOG: &[Entry] = &[
    Entry {
        name: "Qwen4-35B-A3B Uncensored Q4_K_M",
        repo: "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
        files: &["Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"],
        size: 36_007_915_296,
        note: "35B parameters, 3B active per token; hybrid attention",
    },
    Entry {
        name: "Qwen4-35B-A3B UD-Q4_K_M",
        repo: "unsloth/Qwen4-35B-A3B-GGUF",
        files: &[
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        ],
        size: 35_184_587_040,
        note: "35B parameters, 3B active; with MTP blocks for drafting",
    },
    Entry {
        name: "Qwen3-30B-A3B Q4_K_M",
        repo: "unsloth/Qwen3-30B-A3B-GGUF",
        files: &["Qwen3-30B-A3B-Q4_K_M.gguf"],
        size: 18_556_686_912,
        note: "30B parameters, 3B active per token",
    },
    Entry {
        name: "gpt-oss-20b MXFP4",
        repo: "ggml-org/gpt-oss-20b-GGUF",
        files: &["gpt-oss-20b-MXFP4.gguf"],
        size: 12_109_566_624,
        note: "21B parameters, 3.6B active per token",
    },
    Entry {
        name: "Mixtral-8x7B Instruct Q4_K_M",
        repo: "mradermacher/Mixtral-8x7B-Instruct-v0.1-GGUF",
        files: &["Mixtral-8x7B-Instruct-v0.1.Q4_K_M.gguf"],
        size: 28_448_468_384,
        note: "47B parameters, 13B active per token",
    },
    Entry {
        name: "DeepSeek-V2-Lite Chat Q4_K_M",
        repo: "mradermacher/DeepSeek-V2-Lite-Chat-GGUF",
        files: &["DeepSeek-V2-Lite-Chat.Q4_K_M.gguf"],
        size: 10_364_416_768,
        note: "16B parameters, 2.4B active per token",
    },
    Entry {
        name: "OLMoE-1B-7B Instruct Q4_K_M",
        repo: "allenai/OLMoE-1B-7B-0125-Instruct-GGUF",
        files: &["OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf"],
        size: 4_213_512_192,
        note: "7B parameters, 1B active per token; small enough to try first",
    },
];

/// What `hotset auto` wrote to `auto.json`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Auto {
    pub run: Vec<String>,
    pub serve: Vec<String>,
    pub plan: Option<PathBuf>,
    pub uniform: bool,
    pub predicted_tokens_per_second: Option<f64>,
}

impl Auto {
    /// The value after `flag` in the run command, such as the pack path.
    pub fn run_value(&self, flag: &str) -> Option<&str> {
        let at = self.run.iter().position(|a| a == flag)?;
        self.run.get(at + 1).map(String::as_str)
    }
}

/// A model in the models folder.
#[derive(Serialize)]
pub struct Local {
    /// File name; of the first part for a split model.
    pub file: String,
    pub size: u64,
    pub auto: Option<Auto>,
    /// The plan comes from the user's own prompts, not uniform routing.
    pub optimized: bool,
}

/// Folder below the models folder with one model's pack, plans and logs.
pub fn work_dir(models_dir: &Path, file: &str) -> PathBuf {
    let stem = file.strip_suffix(".gguf").unwrap_or(file);
    models_dir
        .join(".hotset")
        .join(hf::split_stem(file).unwrap_or(stem))
}

/// Reads the `auto.json` of a prepared model.
pub fn read_auto(models_dir: &Path, file: &str) -> Option<Auto> {
    let text = std::fs::read_to_string(work_dir(models_dir, file).join("auto.json")).ok()?;
    serde_json::from_str(&text).ok()
}

/// The GGUF models in `dir`, split parts counted with their first.
pub fn scan(dir: &Path) -> Vec<Local> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<(String, u64)> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let meta = e.metadata().ok()?;
            (meta.is_file() && name.ends_with(".gguf") && !name.starts_with("mmproj"))
                .then_some((name, meta.len()))
        })
        .collect();
    files.sort();
    let mut out: Vec<Local> = Vec::new();
    for (file, size) in files {
        if let Some(stem) = hf::split_stem(&file) {
            if let Some(first) = out
                .iter_mut()
                .find(|m| hf::split_stem(&m.file) == Some(stem))
            {
                first.size += size;
                continue;
            }
        }
        let auto = read_auto(dir, &file);
        let optimized = work_dir(dir, &file).join("own.hst").is_file();
        out.push(Local {
            file,
            size,
            auto,
            optimized,
        });
    }
    out
}

/// Whether every file of a catalog entry is in `dir`.
pub fn has(dir: &Path, entry: &Entry) -> bool {
    entry
        .files
        .iter()
        .all(|f| dir.join(hf::local_name(f)).is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_paths_pass_the_download_checks_and_sizes_add_up() {
        for e in CATALOG {
            assert!(hf::parse(e.repo).is_ok(), "{}", e.repo);
            assert!(
                e.files.iter().all(|f| hf::check_path(f).is_ok()),
                "{}",
                e.name
            );
            assert!(e.size > 0);
        }
    }

    #[test]
    fn scan_counts_split_parts_with_their_first_and_skips_other_files() {
        let dir = std::env::temp_dir().join(format!("hotset-studio-scan-{}", std::process::id()));
        std::fs::create_dir_all(dir.join(".hotset/m")).unwrap();
        for (name, len) in [
            ("m-00001-of-00002.gguf", 3),
            ("m-00002-of-00002.gguf", 4),
            ("x.gguf", 1),
            ("x.gguf.part", 9),
            ("mmproj-x.gguf", 1),
        ] {
            std::fs::write(dir.join(name), vec![0; len]).unwrap();
        }
        std::fs::write(
            dir.join(".hotset/m/auto.json"),
            r#"{"run":["hotset-speculate","--pack","p"],"serve":["hotset-server"],"plan":null,"uniform":true,"predicted_tokens_per_second":null}"#,
        )
        .unwrap();
        let got = scan(&dir);
        let summary: Vec<_> = got
            .iter()
            .map(|m| (m.file.as_str(), m.size, m.auto.is_some()))
            .collect();
        assert_eq!(
            summary,
            [("m-00001-of-00002.gguf", 7, true), ("x.gguf", 1, false)]
        );
        assert_eq!(got[0].auto.as_ref().unwrap().run_value("--pack"), Some("p"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
