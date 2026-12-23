//! Hugging Face links, file lists and download URLs. Requests go through the
//! system's `curl`, which ships with Windows 10+, macOS and Linux, so this
//! program carries no TLS stack.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::Serialize;

/// A GGUF file of a repository.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct RemoteFile {
    pub path: String,
    pub size: u64,
    /// Hex hash of the content, so a resumed download never joins two
    /// uploads of the same name; empty when the listing has none.
    #[serde(skip)]
    pub oid: String,
}

/// One model to download: a single GGUF or all parts of a split one.
#[derive(Debug, Serialize, PartialEq)]
pub struct Choice {
    pub name: String,
    pub files: Vec<RemoteFile>,
    pub size: u64,
}

/// Reads `owner/name`, a repository URL or a file URL into the repository
/// and the file the link points to, if any.
pub fn parse(link: &str) -> Result<(String, Option<String>), String> {
    let bad = || format!("`{link}` is not a Hugging Face model link");
    let rest = link.trim().split(['?', '#']).next().unwrap_or_default();
    let unschemed = ["https://", "http://"]
        .iter()
        .find_map(|scheme| rest.strip_prefix(scheme));
    let hosted = ["huggingface.co/", "www.huggingface.co/", "hf.co/"]
        .iter()
        .find_map(|host| unschemed.unwrap_or(rest).strip_prefix(host));
    // A URL must be Hugging Face's; a bare `owner/name` is taken as one.
    let rest = match (unschemed, hosted) {
        (_, Some(path)) => path,
        (None, None) => rest,
        (Some(_), None) => return Err(bad()),
    };
    let parts: Vec<&str> = rest.trim_end_matches('/').split('/').collect();
    let (repo, file) = match parts.as_slice() {
        [owner, name] => ([owner, name], None),
        [owner, name, "tree", _rev] => ([owner, name], None),
        [owner, name, "blob" | "resolve", _rev, path @ ..] if !path.is_empty() => {
            ([owner, name], Some(path.join("/")))
        }
        _ => return Err(bad()),
    };
    if !repo.iter().all(|s| is_name(s)) {
        return Err(bad());
    }
    if let Some(path) = &file {
        check_path(path)?;
    }
    Ok((format!("{}/{}", repo[0], repo[1]), file))
}

/// Lists the GGUF files of `repo`, split parts grouped into one choice.
// shortcut: reads the first page of the listing only (1000 entries on
// 2026-12-22); follow its `Link` header when a repo with more files matters.
pub fn list(repo: &str, token: Option<&str>) -> Result<Vec<Choice>, String> {
    use std::io::Write;
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
    let mut child = Command::new("curl")
        .args([
            "-sSfL",
            "--connect-timeout",
            "10",
            "--max-time",
            "60",
            "-K",
            "-",
        ])
        .args(["-A", "hotset-studio", &url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("curl: {e}; install curl to download models"))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(curl_config(token).as_bytes());
    }
    let out = child.wait_with_output().map_err(|e| format!("curl: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{repo}: {}; private and gated models need a Hugging Face token with access to them (settings)",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let entries: Vec<serde_json::Value> =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("{repo}: {e}"))?;
    let files = entries.iter().filter_map(|e| {
        let path = e["path"].as_str()?;
        let size = e["lfs"]["size"].as_u64().or(e["size"].as_u64())?;
        let oid = e["lfs"]["oid"].as_str().or(e["oid"].as_str()).unwrap_or("");
        Some(RemoteFile {
            path: path.into(),
            size,
            oid: if oid.chars().all(|c| c.is_ascii_hexdigit()) {
                oid.into()
            } else {
                String::new()
            },
        })
    });
    Ok(choices(files.collect()))
}

/// File in the data folder with the token set on the page.
pub const TOKEN_FILE: &str = "hf-token";

/// The Hugging Face token and where it came from: the page, `HF_TOKEN`, or
/// the file `huggingface-cli login` writes.
pub fn token(data: &Path) -> Option<(String, &'static str)> {
    let var = |name| std::env::var_os(name).map(PathBuf::from);
    let read = |path: PathBuf| {
        let text = std::fs::read_to_string(path).ok()?;
        let token = text.trim();
        is_token(token).then(|| token.to_owned())
    };
    let home = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    let cli = var("HF_TOKEN_PATH").or_else(|| {
        var("HF_HOME")
            .or_else(|| var(home).map(|h| h.join(".cache").join("huggingface")))
            .map(|dir| dir.join("token"))
    });
    let env = std::env::var("HF_TOKEN").ok();
    read(data.join(TOKEN_FILE))
        .map(|t| (t, "studio"))
        .or_else(|| {
            env.map(|t| t.trim().to_owned())
                .filter(|t| is_token(t))
                .map(|t| (t, "HF_TOKEN"))
        })
        .or_else(|| cli.and_then(read).map(|t| (t, "huggingface-cli login")))
}

/// Accepts the characters Hugging Face tokens are made of, which also
/// cannot break out of the quoted line of [`curl_config`].
pub fn is_token(token: &str) -> bool {
    (1..=256).contains(&token.len())
        && token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/// curl configuration, read with `-K -` from standard input so the token
/// never shows in the process list. curl sends the header only to
/// huggingface.co, not to the download host it redirects to.
pub fn curl_config(token: Option<&str>) -> String {
    token.map_or_else(String::new, |t| {
        format!("header = \"Authorization: Bearer {t}\"\n")
    })
}

/// URL of a file of `repo` on the main branch.
pub fn url(repo: &str, path: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/main/{path}")
}

/// File name a downloaded file gets in the models folder.
pub fn local_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Refuses paths that could leave the models folder or are no GGUF model.
pub fn check_path(path: &str) -> Result<(), String> {
    if path.ends_with(".gguf") && path.split('/').all(is_name) {
        Ok(())
    } else {
        Err(format!("`{path}` is not a GGUF file of the repository"))
    }
}

fn is_name(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('.')
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// Groups GGUF models: `x-00001-of-00002.gguf` and its parts become one
/// choice named `x`; vision projectors are left out, they are no model.
fn choices(mut files: Vec<RemoteFile>) -> Vec<Choice> {
    files.retain(|f| check_path(&f.path).is_ok() && !local_name(&f.path).starts_with("mmproj"));
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let mut out: Vec<Choice> = Vec::new();
    for file in files {
        let name = split_stem(&file.path).unwrap_or(&file.path).to_owned();
        match out.last_mut() {
            Some(last) if last.name == name && split_stem(&file.path).is_some() => {
                last.size += file.size;
                last.files.push(file);
            }
            _ => out.push(Choice {
                name,
                size: file.size,
                files: vec![file],
            }),
        }
    }
    out
}

/// `x` of a split part `x-00001-of-00003.gguf`.
pub fn split_stem(path: &str) -> Option<&str> {
    let stem = path.strip_suffix(".gguf")?;
    let (head, total) = stem.rsplit_once("-of-")?;
    let (stem, part) = head.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    (digits(part) && digits(total)).then_some(stem)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_reads_repositories_and_file_links() {
        let repo = "unsloth/Qwen3-30B-A3B-GGUF";
        for link in [
            repo,
            "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF",
            "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/tree/main",
            "hf.co/unsloth/Qwen3-30B-A3B-GGUF/",
        ] {
            assert_eq!(parse(link), Ok((repo.into(), None)), "{link}");
        }
        assert_eq!(
            parse("https://huggingface.co/a/b/blob/main/Q4/m-Q4_K_M.gguf?download=true"),
            Ok(("a/b".into(), Some("Q4/m-Q4_K_M.gguf".into())))
        );
    }

    #[test]
    fn parse_and_check_path_refuse_escapes_and_other_sites() {
        for link in [
            "https://example.com/a",
            "a/..",
            "a/b/resolve/main/../x.gguf",
            "a/b/resolve/main/x.bin",
            "a b/c",
            "",
        ] {
            assert!(parse(link).is_err(), "{link}");
        }
        assert!(check_path("..\\x.gguf").is_err());
        assert!(check_path("/x.gguf").is_err());
    }

    #[test]
    fn tokens_go_to_curl_quoted_and_odd_ones_are_refused() {
        assert_eq!(
            curl_config(Some("hf_abc.1-2")),
            "header = \"Authorization: Bearer hf_abc.1-2\"\n"
        );
        assert_eq!(curl_config(None), "");
        assert!(is_token("hf_AbC123"));
        for bad in ["", "a\"b", "a b", "a\nb", "a\\b", &"x".repeat(257)] {
            assert!(!is_token(bad), "{bad:?}");
        }
    }

    #[test]
    fn choices_group_split_parts_and_skip_projectors() {
        let f = |path: &str, size| RemoteFile {
            path: path.into(),
            size,
            oid: String::new(),
        };
        let got = choices(vec![
            f("Q4/m-Q4-00002-of-00002.gguf", 2),
            f("Q4/m-Q4-00001-of-00002.gguf", 1),
            f("m-Q8.gguf", 8),
            f("mmproj-F16.gguf", 1),
            f("README.md", 1),
        ]);
        let names: Vec<_> = got
            .iter()
            .map(|c| (c.name.as_str(), c.size, c.files.len()))
            .collect();
        assert_eq!(names, [("Q4/m-Q4", 3, 2), ("m-Q8.gguf", 8, 1)]);
        assert_eq!(got[0].files[0].path, "Q4/m-Q4-00001-of-00002.gguf");
    }
}
