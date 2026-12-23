# hotset studio

A local web interface for running mixture-of-experts models with
[hotset](https://github.com/Hajjar-Software/hotset) on machines with less
memory than the model needs. In one page it lets you:

- download a model from a short list of tested MoE models, or any GGUF
  model from a Hugging Face link;
- prepare it for the memory of your machine (`hotset auto`), and optimize
  it by recording its own routing on a set of mixed prompts;
- start and stop it as an OpenAI-compatible API on `127.0.0.1`;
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
- `--data DIR` for another folder for settings and logs (default: the
  platform's per-user data folder plus `hotset-studio`),
- `--no-open` to not open a browser.

Then:

1. Set the models folder in **Settings**. Prepared files go into
   `.hotset/<model>` inside it.
2. Download a model, or put a `.gguf` file into the models folder.
3. **Prepare** plans for the memory that is free now, or for the size
   you set (`8G`); stop other large programs first.
4. **Start** serves the model on the API port (default 8080). Any
   OpenAI client works:

   ```python
   from openai import OpenAI
   client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
   ```

5. **Optimize** (only offered when the model does not fit in memory)
   records which experts the model uses on 24 mixed prompts and plans
   again from that. A plan without it assumes every expert is used
   equally often, which is slower; the page shows no predicted speed
   until the model is optimized.

## Security

The page and the API listen on `127.0.0.1` only. The page refuses
requests whose `Host` header is not its own address (against DNS
rebinding), every change must be a JSON POST, so other websites
cannot send forms to it, and every API request must carry the token of
the link it printed, so other users and programs on the machine cannot
drive it. The model's API on the API port has no such token: any
program on the machine can use it, as with llama.cpp's server. Local models are only accepted from the models
folder, and downloads only from Hugging Face.

## Limits

- One model runs at a time, and one task (download, prepare, optimize)
  runs at a time.
- No Hugging Face login: gated models cannot be downloaded.
- No access from other machines.
- Tested by hand on Windows with an NVIDIA GPU. On Linux and macOS
  it builds and its unit tests pass, but it was not tried by hand.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
