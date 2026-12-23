# hotset studio

A local web interface for running mixture-of-experts models with
[hotset](https://github.com/Hajjar-Software/hotset) on machines with less
memory than the model needs. In one page it lets you:

- download a model from a short list of tested MoE models, or any GGUF
  model from a Hugging Face link;
- prepare it for the memory of your machine (`hotset auto`), and optimize
  it by recording its own routing on a set of mixed prompts;
- serve your models through one OpenAI-compatible API: the `model` of a
  request picks the model, and the studio loads or switches to it;
- see what it predicts and what it measures: tokens per second of the
  last request, the average, prompt processing and a speed test.

## Requirements

The studio drives programs it does not contain:

- `hotset` (the command-line tool), from hotset's `main` branch until
  the next release: the studio reads the `auto.json` that `hotset auto`
  writes since then;
- `hotset-server` and `hotset-generate`, built from the same checkout as
  described in hotset's
  [installation guide](https://hajjar-software.github.io/hotset/installation.html)
  (`-DHOTSET_SERVER=ON`; add `-DGGML_CUDA=ON` for an NVIDIA GPU);
- `curl` on the `PATH` (Windows 10 and newer, macOS and most Linux
  distributions ship it).

The studio looks for these programs in the programs folder from the
settings, then next to its own executable, then on the `PATH`.

## Run

```sh
cargo install --git https://github.com/Hajjar-Software/hotset-studio
hotset-studio
```

It opens `http://127.0.0.1:8070/#<token>` in the browser and prints that
link; the token changes with every start. Options:

- `--port N` for another port of the page,
- `--host ADDR` to serve the page on another address, such as `0.0.0.0`
  for other machines (see Security before you do),
- `--data DIR` for another folder for settings and logs (default: the
  platform's per-user data folder plus `hotset-studio`),
- `--no-open` to not open a browser.

Then:

1. Set the models folder in **Settings**. Prepared files go into
   `.hotset/<model>` inside it.
2. Download a model, or put a `.gguf` file into the models folder.
3. **Prepare** plans for the memory that is free now, or for the size
   you set (`8G`); stop other large programs first.
4. Use the API on the API port (default 8080). Any OpenAI client works;
   the `model` field names a prepared model by its file name, with or
   without `.gguf`, and `GET /v1/models` lists them:

   ```python
   from openai import OpenAI
   client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
   client.chat.completions.create(model="stories15M_MOE-Q8_0", messages=[...])
   ```

   **Start** loads a model ahead of the first request.

5. **Optimize** (only offered when the model does not fit in memory)
   records which experts the model uses on 24 mixed prompts and plans
   again from that. A plan without it assumes every expert is used
   equally often, which is slower; the page shows no predicted speed
   until the model is optimized.

## Models, tasks and the API

- One model is in memory at a time. A request for another model waits
  until the running requests are answered, then the studio switches.
  A request without a known `model` goes to the running model. Prepare
  and optimize also wait for running requests; **Start** and **Stop** on
  the page end them.
- Downloads, preparations and optimizations queue up and run one after
  another; each can be cancelled, also while it waits.
- Gated and private models need a Hugging Face token. The studio uses
  the one saved in **Settings**, else `HF_TOKEN`, else the token
  `huggingface-cli login` stored. It never shows the token back and
  hands it to `curl` on standard input, not on the command line.

## Security

The page and the API listen on `127.0.0.1` unless you choose otherwise.
The page refuses requests whose `Host` header is not its own address
(against DNS rebinding), every change must be a JSON POST, so other
websites cannot send forms to it, and every change and every read of its
state must carry the token of the link it printed, so other users and
programs on the machine cannot drive it. Local models are only accepted
from the models folder, and downloads only from Hugging Face.

`--host` with another address drops the `Host` check, and the token
then crosses the network unencrypted. Whoever reads it controls the
studio, including the programs folder it runs programs from: use it
only on a network you trust.

On `127.0.0.1` the API needs no key: any program on the machine can use
it, as with llama.cpp's server. **API for other machines** in the
settings makes it listen on all addresses, and every client then needs
the key the page shows (`Authorization: Bearer <key>`, the `api_key` of
OpenAI clients), also on this machine; only llama.cpp's chat page at
`/` loads without it and asks for it. The traffic is not encrypted, so
use it only on networks you trust, or put a TLS proxy in front.

## Testing

`cargo test` runs the unit tests. The e2e workflow builds hotset and
`hotset-server` on Linux, macOS and Windows, then `scripts/e2e.py`
drives the studio: download and prepare a small MoE model, chat with it
through the API and stop it.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
