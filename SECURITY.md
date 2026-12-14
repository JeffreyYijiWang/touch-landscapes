# Security and privacy

Treat contact images, camera frames, pose logs and derived meshes as private data. A surface can preserve identifying detail even after filenames and image metadata are removed. Use synthetic examples in public reports.

- Serve only the viewer's `public/` directory on loopback for local use. Keep captures and credentials outside that directory. Git ignore rules do not prevent an HTTP server from serving a file.
- Inspect generated JSON for full paths, timestamps, camera identifiers and calibration information before sharing. Keep personal data out of issues and build logs.
- The optional hosted app relies on a platform gateway for identity. Prevent direct origin access and remove untrusted client identity headers at ingress. Configure private storage, body limits and owner isolation before using real data. The local test identity is for development only.
- Treat recordings and mesh files as untrusted inputs. Review planned motion in simulation. Keep firmware protections enabled. A planned route provides no obstacle detection.
- If a credential is exposed, revoke it and replace it. Removing a file in a later commit leaves earlier copies in history.

Report a vulnerability privately to the repository owner through a verified private channel. Include the affected revision, impact and a minimal synthetic reproduction. Avoid putting sensitive details in a public issue.
