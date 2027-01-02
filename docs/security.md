# Security

*A service that executes the code of others must be explicit about whom it trusts. This chapter states what an
attacker could do, which protections exist and how they are built, what they cost, and what they do not cover.*

## Threat model

The purpose of the backend is to run code for its clients: a client can load any
kernel, and several CUDA functions read files or take host addresses. **Whoever can
open a connection to an unprotected backend can run code with the privileges of its
user.** An attacker on the path can read models and data, or change them.

The defaults follow from this: the backend listens on the loopback interface, and
prints a warning when connections are not authenticated.

## Modes

| `mode` | Who can connect | Content on the network | Use it on |
| --- | --- | --- | --- |
| `none` (default) | everybody who reaches the port | in clear | loopback, SSH tunnels |
| `authenticate` | holders of the key | in clear, not protected from changes | trusted cluster networks |
| `encrypt` | holders of the key | TLS 1.3: secret and tamper-proof | everything else |

`authenticate` proves the identity of the peers when the connection opens, and then
steps aside. It keeps strangers out at no cost in bandwidth. It does not stop an
attacker who can *modify* the traffic of an established connection: where that is
conceivable, use `encrypt`.

![Handshake: session identifier in clear, then TLS 1.3 with a shared key, then the chosen mode](figures/security.svg)

## Configuration

Create a key, and copy it to the clients through a channel you trust:

```bash
(umask 077; openssl rand -hex 32 > /etc/gvirtus/psk)
```

Then, in `properties.json` on **both** sides:

```json
"security": { "mode": "encrypt", "psk_file": "/etc/gvirtus/psk" }
```

The file must be readable by its owner only, and hold at least 32 characters. Any
problem (file missing, readable by others, too short, unknown mode, GVirtuS built
without OpenSSL) is an error, and a server that finds one does not start. There is no fallback to an
unprotected connection, and a client configured for a weaker mode than the server is refused.

## Construction

* TLS 1.3 with an external pre-shared key, through OpenSSL. No protocol was
  invented, and there are no certificates to manage.
* The key exchange is always combined with ephemeral Diffie-Hellman: traffic
  recorded today stays secret even if the key is disclosed later.
* AES-128-GCM where the processor accelerates it, otherwise ChaCha20-Poly1305, as
  on the Raspberry Pi up to model 4.
* The session identifier, first sent in clear to reach the right process, is
  repeated under the protection of TLS and compared.
* Each direction gets a new key after 2^22 records, 64 GiB of large copies. AES-GCM is considered safe
  up to 2^24.5 with the same key (RFC 8446, 5.5), which a fast network reaches in minutes, and OpenSSL
  leaves the renewal to the application.
* The further connections of a session, those for large copies included, go through the same
  handshake, and carry nothing before it.
* OpenSSL is in a library of its own, loaded on demand, isolated from the copy that
  the application may contain.

The messages are described in [The communication protocol](protocol.md#security).

The build option `GVIRTUS_SECURITY` is `AUTO` (enabled when OpenSSL 1.1.1 or later
is found), `ON` or `OFF`.

## Before authentication

Whoever reaches the port can open a connection, and each costs the server a process, or a thread of a
session. What can be done without the key is therefore limited, in every mode:

* **Content.** Only the request that names a session is read, of at most 1024 bytes. Everything else closes the
  connection.
* **Time.** 15 seconds for that request, and 15 for the handshake. They are deadlines: a peer that sends
  one byte now and then gains nothing over a silent one.
* **Number.** At most 128 clients without a session, and 64 connections for each session. Beyond that a newcomer
  waits until one is authenticated, or is one second old and with TCP makes room. Honest clients need some milliseconds.
* **Place.** A client that is slow to connect is waited for by its own process or thread, not by the one that accepts
  the others. RDMA is an exception of at most 5 seconds: the adapter must complete the connection first.
* **Effect.** Strangers do not keep a session alive, and the lack of processes or files that they may cause
  delays the service but does not end it.

Inside the server machine, the connections of a session are handed over through a local socket. Its
name is visible to all the users of the machine; only processes of the same user are believed.

## What it costs

Authentication has no measurable cost after the connection. Encryption adds 2 to
5 µs to a round trip on fast networks and about 30 µs on the Ethernet measured. One connection
can carry only what one processor core encrypts, 1.7 to 3 GB/s; large copies use eight, and
lose 1 to 5% on the nodes of the cluster, about 40% on the workstation: see the [measures](performance.md#security).

## What it does not do

* **The client must trust the server.** The results, the content of memory and the errors are what the server
  says. It can have a function run in the client only if the program registered it, but it chooses when, and with which
  content. With `none` and `authenticate`, whoever can modify the traffic can do the same.
* **The layout of the memory of the client is not secret.** The client [tells the server which addresses it
  uses](protocol.md#addresses-of-the-client). With `none` and `authenticate` who listens on the network reads them
  too, which may help to exploit a defect of the program in spite of its random addresses. `encrypt` hides them from
  the network, not from the server.
* **A flood is attenuated, not stopped.** Strangers who open connections faster than the server drops them
  delay new clients, and new threads of the programs that run: with 200 strangers in its session, a program needed 33
  seconds instead of one. Work in progress is not affected. Close the port to who has no business there.
* **A server can send its clients to others.** With [GPUs of several
  machines](deployment.md#gpus-of-several-machines), the client connects to the addresses that the first server names.
  It uses its own security settings there too, whatever the server says: who does not have the key is refused. All
  those servers must therefore share the key, and whoever holds it can play any of them.
* **Users are not distinguished.** Holders of the key are equivalent, and all
  sessions run as the user of the backend. Do not run it as root. To separate
  groups, run a backend for each, with different users, keys and ports.
* **Sessions are isolated by the operating system and by the driver**, not by
  GVirtuS. The GPU itself does not partition caches or time.
* **There are no quotas.** A client can fill the memory of the GPU. Limit the
  devices a backend can see with `CUDA_VISIBLE_DEVICES`.
* **The shared key is not replaced by itself.** Write a new file and restart the backend.

## What was verified

| Attack or mistake | Result |
| --- | --- |
| wrong, short, missing key; key readable by others; no security; a weaker mode | refused, with the reason in the log |
| one bit changed in an encrypted message | the connection ends |
| random bytes, HTTP, malformed names of a session, another request before it | refused, and the next client is served |
| one byte a second, before the session request | dropped after 15 s |
| one byte now and then, in the TLS handshake | dropped when the time is over |
| 300 connections that say nothing | 128 processes; a client is served within a second |
| 200 strangers in the session of a running program, whose identifier they know | the program ends well, late; the session ends without waiting for them |
| 16 clients frozen while they connect, over TCP, RDMA and UCX | the next is served within a second |
| a silent process on the local socket of a session | the next thread joins within 3 s |
| one connection of a program cut, among several in use | every thread receives an error; none waits |
| hundreds of renewals of the key | the content arrives intact |

The first two, the handshake and the renewals are in the unit test `secure-communicator`; the session, without a
GPU, in `session`. The others are in `protocol_faults.py`, which ran with `encrypt` and with `authenticate`. Not
tested: a local socket used by *another* user, which needs two accounts, and a server that asks for a function
that it was never given.
