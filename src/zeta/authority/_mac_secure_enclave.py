"""macOS-only Security.framework adapter. No framework is opened at import.

The synchronous OS seam owns all CF objects and the per-operation LAContext.
Callers run it in a worker and receive public bytes or a DER signature only.
"""

from __future__ import annotations

import ctypes as c
import secrets
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from hmac import compare_digest

from . import root_authorization as proof
from . import wire as w

_REASON = b"Authorize this Zeta root operation"
_P = c.c_void_p
_INDEX = c.c_long
_STATUS = {-128: "user_canceled", -25293: "user_presence_failed", -25300: "credential_missing",
           -25308: "interaction_not_allowed", -25291: "setup_required", -34018: "setup_required"}
_LA = {-1: "user_presence_failed", -2: "user_canceled", -3: "user_canceled",
       -4: "user_canceled", -5: "setup_required", -6: "setup_required", -7: "setup_required",
       -8: "user_presence_failed", -9: "user_canceled", -1004: "interaction_not_allowed"}


def _bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, list(args)
    return fn


class _Security:
    def __init__(self):
        def framework(name):
            return c.CDLL(f"/System/Library/Frameworks/{name}.framework/{name}")

        self.sec = sec = framework("Security")
        self.cf = cf = framework("CoreFoundation")
        self.la = framework("LocalAuthentication")
        objc = c.CDLL("/usr/lib/libobjc.A.dylib")
        self.cls = _bind(objc, "objc_getClass", _P, c.c_char_p)
        self.sel = _bind(objc, "sel_registerName", _P, c.c_char_p)
        self.send = c.cast(objc.objc_msgSend, _P)
        self.release = _bind(cf, "CFRelease", None, _P)
        self.make_data = _bind(cf, "CFDataCreate", _P, _P, c.c_char_p, _INDEX)
        self.data_ptr = _bind(cf, "CFDataGetBytePtr", _P, _P)
        self.data_len = _bind(cf, "CFDataGetLength", _INDEX, _P)
        self.make_dict = _bind(cf, "CFDictionaryCreate", _P, _P, _P, _P, _INDEX, _P, _P)
        self.number = _bind(cf, "CFNumberCreate", _P, _P, c.c_int, _P)
        self.make_string = _bind(cf, "CFStringCreateWithCString", _P, _P, c.c_char_p, c.c_uint32)
        self.error_code = _bind(cf, "CFErrorGetCode", _INDEX, _P)
        self.error_domain = _bind(cf, "CFErrorGetDomain", _P, _P)
        self.equal = _bind(cf, "CFEqual", c.c_bool, _P, _P)
        self.lookup = _bind(sec, "SecItemCopyMatching", c.c_int32, _P, c.POINTER(_P))
        self.public = _bind(sec, "SecKeyCopyPublicKey", _P, _P)
        self.export = _bind(sec, "SecKeyCopyExternalRepresentation", _P, _P, c.POINTER(_P))
        self.signature = _bind(sec, "SecKeyCreateSignature", _P, _P, _P, _P, c.POINTER(_P))
        self.create = _bind(sec, "SecKeyCreateRandomKey", _P, _P, c.POINTER(_P))
        self.access = _bind(sec, "SecAccessControlCreateWithFlags", _P, _P, _P, c.c_ulong, c.POINTER(_P))

    def _message(self, obj, selector, *args, result=_P):
        return c.CFUNCTYPE(result, _P, _P, *([_P] * len(args)))(self.send)(obj, self.sel(selector), *args)

    def _sec(self, name):
        return _P.in_dll(self.sec, "kSec" + name).value

    @staticmethod
    def _keep(stack, value, release):
        w.require(bool(value), "adapter_unhealthy")
        stack.callback(release, value)
        return value

    def _dict(self, stack, **rows):
        # Values are owned by the enclosing ExitStack, including nested dictionaries.
        count = len(rows)
        return self._keep(stack, self.make_dict(None, (_P * count)(*(self._sec(k) for k in rows)),
                                                (_P * count)(*rows.values()), count,
                                                c.addressof(c.c_byte.in_dll(self.cf, "kCFTypeDictionaryKeyCallBacks")),
                                                c.addressof(c.c_byte.in_dll(self.cf, "kCFTypeDictionaryValueCallBacks"))),
                          self.release)

    def _data(self, stack, data):
        return self._keep(stack, self.make_data(None, data, len(data)), self.release)

    def _string(self, stack, data):
        return self._keep(stack, self.make_string(None, data, 0x08000100), self.release)

    def _call(self, stack, fn, *args):
        error = _P()
        value = fn(*args, c.byref(error))
        if error.value:
            stack.callback(self.release, error.value)
        if not value and error.value:
            domain = self.error_domain(error)
            code = self.error_code(error)
            if self.equal(domain, _P.in_dll(self.cf, "kCFErrorDomainOSStatus")):
                raise w.AuthorityRefusal(_STATUS.get(code, "adapter_unhealthy"))
            if self.equal(domain, self._string(stack, b"com.apple.LocalAuthentication")):
                raise w.AuthorityRefusal(_LA.get(code, "adapter_unhealthy"))
        return self._keep(stack, value, self.release)

    def _bytes(self, value, minimum, maximum):
        length = self.data_len(value)
        w.require(minimum <= length <= maximum, "adapter_unhealthy")
        return c.string_at(self.data_ptr(value), length)

    def _point(self, stack, private):
        public = self._keep(stack, self.public(private), self.release)
        # Never pass the private reference to the export interface.
        return self._bytes(self._call(stack, self.export, public), 65, 65)

    @contextmanager
    def _context(self, stack):
        with ExitStack() as objc:
            pool = self._message(self.cls(b"NSAutoreleasePool"), b"new")
            self._keep(objc, pool, lambda obj: self._message(obj, b"drain", result=None))
            context = self._message(self.cls(b"LAContext"), b"new")
            self._keep(objc, context, lambda obj: self._message(obj, b"release", result=None))
            objc.callback(self._message, context, b"invalidate", result=None)
            self._message(context, b"setLocalizedReason:", self._string(stack, _REASON), result=None)
            yield context

    def enroll(self, tag):
        with ExitStack() as stack:
            yes = _P.in_dll(self.cf, "kCFBooleanTrue").value
            size = self._keep(stack, self.number(None, 9, c.byref(c.c_int(256))), self.release)
            # kSecAccessControlPrivateKeyUsage | kSecAccessControlUserPresence
            access = self._call(stack, self.access, None,
                                self._sec("AttrAccessibleWhenPasscodeSetThisDeviceOnly"), (1 << 30) | 1)
            attrs = self._dict(stack, AttrIsPermanent=yes, AttrApplicationTag=self._data(stack, tag),
                               AttrAccessControl=access)
            params = self._dict(stack, AttrKeyType=self._sec("AttrKeyTypeECSECPrimeRandom"),
                                AttrKeySizeInBits=size, AttrTokenID=self._sec("AttrTokenIDSecureEnclave"),
                                PrivateKeyAttrs=attrs)
            return self._point(stack, self._call(stack, self.create, params))

    def sign(self, tag, expected, message):
        with ExitStack() as stack, self._context(stack) as context:
            query = self._dict(stack, Class=self._sec("ClassKey"), AttrApplicationTag=self._data(stack, tag),
                               AttrKeyClass=self._sec("AttrKeyClassPrivate"),
                               AttrKeyType=self._sec("AttrKeyTypeECSECPrimeRandom"),
                               AttrTokenID=self._sec("AttrTokenIDSecureEnclave"),
                               MatchLimit=self._sec("MatchLimitOne"),
                               ReturnRef=_P.in_dll(self.cf, "kCFBooleanTrue").value,
                               UseAuthenticationContext=context,
                               UseDataProtectionKeychain=_P.in_dll(self.cf, "kCFBooleanTrue").value)
            private = _P()
            status = self.lookup(query, c.byref(private))
            w.require(status == 0, _STATUS.get(status, "adapter_unhealthy"))
            self._keep(stack, private.value, self.release)
            w.require(compare_digest(self._point(stack, private), expected), "credential_mismatch")
            return self._bytes(self._call(stack, self.signature, private,
                                          self._sec("KeyAlgorithmECDSASignatureMessageX962SHA256"),
                                          self._data(stack, message)), 1, 256)


class MacSecureEnclaveRootAdapter:
    @staticmethod
    def _run(operation, *args):
        try:
            return getattr(_Security(), operation)(*args)
        except (OSError, AttributeError, ValueError, c.ArgumentError):
            raise w.AuthorityRefusal("adapter_unhealthy") from None

    def enroll(self, *, not_before: str, not_after: str) -> dict:
        """Explicit setup only. Validate validity bounds before creating a key."""
        bounds = w.interval(not_before, not_after)
        w.duration(bounds, timedelta(days=366))
        tag = secrets.token_bytes(32)
        point = self._run("enroll", tag)
        row = {"version": 2, "kind": "secure_enclave", "algorithm": "ES256",
               "credential_id": proof.enclave_credential_id(point, tag), "public_key_x963": proof.b64(point),
               "keychain_application_tag": proof.b64(tag), "access_policy": "private_key_usage+user_presence",
               "not_before": not_before, "not_after": not_after}
        return proof.descriptor({**row, "root_key_id": proof.descriptor_id(row)})

    def sign(self, root: dict, expected: proof.RootProofExpectation) -> dict:
        signature = self._run("sign", w.binary(root["keychain_application_tag"], 32),
                              w.binary(root["public_key_x963"], 65), expected.message)
        return {"version": 2, "domain_map_version": 1, "kind": "secure_enclave",
                "root_key_id": root["root_key_id"], "credential_id": root["credential_id"],
                "object_kind": expected.kind, "object_digest": expected.digest, "signature": proof.b64(signature)}
