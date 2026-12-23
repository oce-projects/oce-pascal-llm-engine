# Security

## What to know before you run it

- **The servers have no API key.** Whoever can reach the port can use the model. `docker/run.sh` puts the server on an internal Docker
  network that only the host can reach: keep it so, or put something in front that checks who is asking.
- **Do not open the port to the internet.**
- The container runs without privileges, as your user, and sees one folder.
- The engines read GGUF files in native code. **Load model files only from people you trust.**
- What a model writes is not checked. If a program runs the commands a model proposes, that program must check them.
- The logs hold numbers, not texts.

## Reporting a problem

Please do not write the details in a public issue. Use "Report a vulnerability" in the repository's **Security** tab. If it is not there, open
an issue that says only that you found something, and you will be told where to write.

One person keeps this project in spare time: there is no promised time for an answer. Only the newest version gets fixes.
