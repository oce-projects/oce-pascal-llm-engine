# Set up

There is no installer yet. These are the steps of the measured machine, for **Qwen4 on two Tesla P40**. One card, three cards and the other
models: do these steps, then change the build and the configuration as [ENGINES](ENGINES.md) says.

## What you need

| | |
|---|---|
| Cards | two Tesla P40 24 GB, best if they can reach each other over PCIe |
| Driver | one that still supports Pascal: 580 was used |
| RAM | 64 GB free; the n-gram embeddings alone take 22.3 GB |
| Disk | 100 GB: 60 GB of model, the image, the build |
| Software | Docker |

## Steps

One folder holds everything. It is called `$DATA` here.

1. Clone this repository into `$DATA/repo`.
2. Build the image: `docker build -t oce-pascal:cuda12.6 $DATA/repo/docker`
3. Build the engine (6-10 minutes, 3 GB of RAM):
   `docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e ARCH=sm_61 -v $DATA:/data -w /data/repo oce-pascal:cuda12.6 bash engine-q4e/build.sh`
4. Clone [Strata](https://github.com/Niko1221/Strata) at tag `v0.2.9` into `$DATA/strata-v0.2.9`. It is the API server.
5. Inside the image, make Strata's `.venv` and install its `requirements.txt`.
6. Teach it the model: `python3 /data/repo/engine-q35/serve_qwen4.py /data/strata-v0.2.9`
7. Put the two GGUF parts of Qwen4-35B-A3B Q8_0 in `$DATA/models`. The measured files are Unsloth's.
8. Make the tokenizer folder with Strata's tool: `tools/strata_tokenizer.py --gguf FIRST_PART --out /data/prep`
9. `mkdir -p $DATA/log` and copy `configs/p40-2x-q8.json` into `$DATA`.
10. Start: `DATA=$DATA $DATA/repo/docker/run.sh p40-2x-q8.json`

For **another model**, step 3 has another command and step 9 another file: [ENGINES](ENGINES.md#build). GPT-OSS does not need Strata. With one
card or three, name them: `CARDS="0"` or `CARDS="0 1 2"` before the command of step 10.

Loading took 150 to 170 s from a SATA disk. The measured machine starts the same engine through its own launcher; `docker/run.sh` with this
configuration was not run after the settings of 0.1.6. If a step fails, please open an issue.

## First request

The server listens on port 8080 of the container. Only the host can reach it, and it has no API key.

```bash
IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' oce-pascal)
curl http://$IP:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a haiku about old graphics cards."}],
  "max_tokens": 200,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

Without `chat_template_kwargs` the model thinks before it answers. Tools, streaming and JSON schemas follow the OpenAI format.

## Check that it is right

```bash
python3 tools/bench_speed.py http://$IP:8080 speed.json
python3 tools/known_answers.py http://$IP:8080 qwen4-35b-a3b answers.json --save
```

The first prints speeds to compare with [ALL_RESULTS](ALL_RESULTS.md). The second saves the answers of your engine, to compare after a change.

## When something is wrong

[TROUBLESHOOTING](TROUBLESHOOTING.md) has the list.
