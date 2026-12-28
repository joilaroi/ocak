"""Executable fault model. No claim of Rust, server or device execution."""
from dataclasses import dataclass, field
import unittest

@dataclass
class Session:
    kv: list = field(default_factory=list)
    snapshots: dict = field(default_factory=dict)
    state: int = 0
    status: int = 0
    rng: int = 17
    retired: bool = False
    can_reset: bool = False

    def discard(self):
        if self.can_reset:
            self.kv.clear()
            self.snapshots.clear()
            self.state = 0
            self.rng = 17
        else:
            self.retired = True

    def request(self, prompt, failure=None):
        if self.retired:
            raise RuntimeError("retired")
        if failure == "admission":
            return "reject", []
        published = []
        prefix = max((k for k in self.snapshots if prompt.startswith(k)), key=len, default="")
        self.kv = list(prefix)
        self.state = self.snapshots.get(prefix, 0)
        self.rng = 17
        for symbol in prompt[len(prefix):]:
            self.kv.append(symbol)
            self.state = (self.state * 31 + ord(symbol)) % 65521
            self.snapshots["".join(self.kv)] = self.state
        if failure == "route":
            self.status |= 1
        if self.status or failure in ("oom", "lost", "submit"):
            self.retired = True
            return ("lost" if failure == "lost" else "rebuild"), published
        if failure == "nan":
            self.discard()
            return "nan", []
        for i in range(3):
            self.rng = (self.rng * 131 + self.state) % 65521
            published.append(self.rng)
            if failure == "cancel":
                self.discard()
                return "cancelled", published
        return "ok", published

class Recovery(unittest.TestCase):
    def test_safe_boundary(self):
        for fault in ("cancel","nan","route","lost","submit","oom"):
            for prompt in ("abcd","xyz"):
                s = Session(can_reset=True)
                s.request("abc")
                cause, tokens = s.request("abcd", fault)
                if fault in ("cancel","nan"):
                    self.assertEqual(cause, "cancelled" if fault=="cancel" else fault)
                    self.assertEqual(len(tokens), int(fault=="cancel"))
                    self.assertEqual(s, Session(can_reset=True))
                    self.assertEqual(s.request(prompt), Session().request(prompt))
                else:
                    with self.assertRaises(RuntimeError): s.request(prompt)

    def test_after_fault(self):
        for fault in ["route","oom","submit","lost","cancel","admission"]:
            for prompt in ["abcde", "xyz"]:
                s = Session()
                s.request("abc")
                prior = repr(s)
                terminal, tokens = s.request("abcd", fault)
                self.assertEqual(len(tokens), int(fault == "cancel"))
                if fault == "admission":
                    self.assertEqual(prior, repr(s))
                else:
                    with self.assertRaises(RuntimeError):
                        s.request(prompt)
                    s = Session()
                self.assertEqual(s.request(prompt), Session().request(prompt))
                self.assertEqual(s.status, 0)
                print(fault, terminal, prompt, "fresh-equivalent (model)")

if __name__ == "__main__":
    unittest.main()
