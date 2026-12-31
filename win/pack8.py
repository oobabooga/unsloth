import glob, io, os, sys, tarfile
from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding, pkcs7
W, C, D = sys.argv[1:4]
F = os.path.join(W, 'h')
b = io.BytesIO()
with tarfile.open(fileobj=b, mode='w:gz') as t:
    t.add(os.path.join(F, 'out'), 'out', filter=lambda x: None if x.name.endswith(('.gguf', 'studio_home')) else x)
    for f in glob.glob(os.path.join(F, '*.json')) + glob.glob(os.path.join(W, 'out', '*.*')):
        t.add(f, os.path.basename(f) if f.startswith(F) else 'out/' + os.path.basename(f))
e = pkcs7.PKCS7EnvelopeBuilder().set_data(b.getvalue()).add_recipient(x509.load_pem_x509_certificate(open(C, 'rb').read())).encrypt(Encoding.DER, [pkcs7.PKCS7Options.Binary])
os.makedirs(os.path.dirname(D), exist_ok=True)
open(D, 'wb').write(e)
print('packed', len(e))
