"""R092 independent Core Python oracle. No private input is ever printed.

Only isolated test backups, never a real wallet. stdout is a fixed PASS/FAIL.
Python is an independent test oracle, not the production generator/secret store.
"""
import pathlib
import sys


def main():
    core, backup = map(pathlib.Path, sys.argv[1:3])
    sys.path.insert(0, str(core / "test" / "functional"))
    from test_framework.descriptors import descsum_check, descsum_create
    from test_framework.key import compute_xonly_pubkey, sign_schnorr, verify_schnorr, tweak_add_privkey
    from test_framework.script import taproot_construct
    from test_framework.segwit_addr import encode_segwit_address, decode_segwit_address

    if not 150 <= backup.stat().st_size <= 2048:
        return False
    fields = backup.read_text(encoding="ascii").splitlines()
    if fields[:2] != ["HORIZON-RIECOIN-VANITY-1", "network=ric-mainnet"]:
        return False
    address = fields[2].removeprefix("address=")
    descriptor = fields[3].removeprefix("descriptor=")
    if not descsum_check(descriptor):
        return False
    shape, key = descriptor.split("(", 1)
    secret = bytes.fromhex(key.split(")", 1)[0].removeprefix("prv"))
    internal, _ = compute_xonly_pubkey(secret)
    if shape == "tr":
        tap = taproot_construct(internal)
        output = tap.output_pubkey
        signing_key = tweak_add_privkey(secret, tap.tweak)
    elif shape == "rawtr":
        output, signing_key = internal, secret
    else:
        return False
    derived = encode_segwit_address("ric", 1, output)
    decoded_version, decoded_output = decode_segwit_address("ric", address)
    if address != derived or decoded_version != 1 or bytes(decoded_output) != output:
        return False
    # Independent Python group arithmetic, BIP340 signature and verification.
    challenge = bytes.fromhex("42" * 32)
    signature = sign_schnorr(signing_key, challenge)
    if not verify_schnorr(output, signature, challenge):
        return False
    # Check a public descriptor independently as well as the private checksum.
    public = descsum_create(shape + "(" + internal.hex() + ")")
    return descsum_check(public)


try:
    ok = main()
except BaseException:
    ok = False  # Never expose parser exceptions or a traceback containing secrets.
print("RIECOIN_CORE_PYTHON_ORACLE_PASS" if ok else "RIECOIN_CORE_PYTHON_ORACLE_FAIL")
sys.exit(0 if ok else 1)
