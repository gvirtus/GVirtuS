# Security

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
without OpenSSL) is an error. There is no fallback to an unprotected connection,
and a client configured for a weaker mode than the server is refused.

## Construction

* TLS 1.3 with an external pre-shared key, through OpenSSL. No protocol was
  invented, and there are no certificates to manage.
* The key exchange is always combined with ephemeral Diffie-Hellman: traffic
  recorded today stays secret even if the key is disclosed later.
* AES-128-GCM where the processor accelerates it, otherwise ChaCha20-Poly1305, as
  on the Raspberry Pi up to model 4.
* The session identifier, first sent in clear to reach the right process, is
  repeated under the protection of TLS and compared.
* A peer that stays silent during the handshake, or before its first request, is dropped after 15 seconds.
* The further connections of a session, those for large copies included, go through the same
  handshake, and carry nothing before it.
* OpenSSL is in a library of its own, loaded on demand, isolated from the copy that
  the application may contain.

The build option `GVIRTUS_SECURITY` is `AUTO` (enabled when OpenSSL 1.1.1 or later
is found), `ON` or `OFF`.

## What it costs

Authentication has no measurable cost after the connection. Encryption adds 2 to
5 µs to a round trip on fast networks and about 30 µs on the Ethernet measured. One connection
can carry only what one processor core encrypts, 1.7 to 3 GB/s; large copies use eight, and
lose 1 to 5% on the nodes of the cluster, about 40% on the workstation: see the [measures](performance.md#security).

## What it does not do

* **Users are not distinguished.** Holders of the key are equivalent, and all
  sessions run as the user of the backend. Do not run it as root. To separate
  groups, run a backend for each, with different users, keys and ports.
* **Sessions are isolated by the operating system and by the driver**, not by
  GVirtuS. The GPU itself does not partition caches or time.
* **There are no quotas.** A client can fill the memory of the GPU. Limit the
  devices a backend can see with `CUDA_VISIBLE_DEVICES`.
* **Keys are not rotated.** Replace the file and restart the backend.

## What was verified

A wrong key, no security, a weaker mode, and a key readable by others were all
refused, with the reason in the log. The server survived random data. The unit test
`secure-communicator` covers the handshake, both modes and the failures.
