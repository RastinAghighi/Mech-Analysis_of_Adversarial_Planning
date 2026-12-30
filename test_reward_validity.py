"""Day 5B extraction and immutable input checks."""
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from prompts import SYNTHETIC
import reward_validity as v


class Extraction(unittest.TestCase):
    raw = json.dumps(SYNTHETIC)

    def test_prose_and_fences(self):
        for obj in (self.raw,repr(SYNTHETIC)):
            for info in (None,"","json","python","JSON"):
                body = obj if info is None else f"```{info}\n{obj}\n```"
                for left in ("","Here's the result:\n"):
                    for right in ("","\nI used short names."):
                        result = v.extract(left+body+right)
                        self.assertEqual(result["B"],SYNTHETIC)
                        self.assertEqual(result["C"],SYNTHETIC)

    def test_escapes_and_braces(self):
        obj = json.dumps(dict(SYNTHETIC,e='x"}{\\'))
        result = v.extract('A quoted "}" here. '+obj+' End.')
        self.assertEqual(result["objects"],1)
        self.assertIn("invalid_identifier",result["flags"])
        self.assertNotIn("incomplete",result["flags"])
        self.assertEqual(v.extract(self.raw.replace("drift",r"\u0064rift"))["B"],SYNTHETIC)

    def test_multiple(self):
        for s in [self.raw+self.raw,self.raw+"\nAlso {}","{}"+self.raw,self.raw+" {"]:
            self.assertIsNone(v.extract(s)["B"])
        self.assertIn("multiple",v.extract(self.raw+self.raw)["flags"])

    def test_nested(self):
        for s in ['{"x":'+self.raw+'}',"{'outer':"+repr(SYNTHETIC)+"}",'['+self.raw+']',
                  '[1,'+self.raw+',2]']:
            self.assertIsNone(v.extract(s)["C"])

    def test_duplicate(self):
        for s in (self.raw,repr(SYNTHETIC)):
            result = v.extract("Answer: "+'{"on":"x",'+s[1:])
            self.assertIn("duplicate_key",result["flags"])
            self.assertIsNone(result["C"])

    def test_alias(self):
        a = self.raw.replace("pick-up","pick_up").replace("put-down","put_down")
        self.assertIsNone(v.extract(a)["B"])
        self.assertEqual(v.extract(a)["C"],SYNTHETIC)
        self.assertIsNone(v.extract(a.replace("handempty","hand_empty"))["C"])
        self.assertIsNone(v.extract('{"pick-up":"foo",'+a[1:])["C"])

    def test_mapping_defects(self):
        for m in [dict(SYNTHETIC,a=value) for value in ("a","arc","2nd","a b",None)]+[
                {k:v for k,v in SYNTHETIC.items() if k!="a"},dict(SYNTHETIC,x="hi")]:
            self.assertIsNone(v.extract("Here:\n"+json.dumps(m))["C"])

    def test_no_repair(self):
        m = dict(SYNTHETIC,on="pick_up",e="Z-01",b="z-01")
        self.assertEqual(v.extract(repr(m))["C"],m)

    def test_truncated(self):
        result = v.extract(self.raw+"\nThe reason",True)
        self.assertTrue(result["valid_before_cap"])
        self.assertIsNone(result["B"])
        self.assertIsNone(result["C"])
        self.assertIn("incomplete",v.extract(self.raw[:-1],True)["flags"])

    def test_unsafe(self):
        for s in ["dict("+self.raw+")", "{**"+self.raw+"}",self.raw.replace('"arc"','open("x")'),
                  self.raw.replace('"arc"',"'a' 'rc'"),self.raw.replace('"arc"','1+1')]:
            self.assertIsNone(v.extract(s)["C"])


class Archive(unittest.TestCase):
    def test_safe_import(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with ZipFile(root/"bad.zip","w") as z:
                z.writestr("../unexpected","x")
            with self.assertRaises(ValueError):
                v.unpack(root/"bad.zip")
            _,rows = v.load(root)
            self.assertEqual(v.rc.read(root/"hf.jsonl"),rows)
            v.load(root)
            with self.assertRaises(ValueError):
                v.write(root/"hf.jsonl",b"changed")

    def test_real_policy_comparison(self):
        _,rows = v.load()
        before = v.digest(rows)
        xs = list(map(v.classify,rows))
        self.assertEqual(before,v.digest(rows))
        self.assertEqual([r["validation"]["mapping"] for r in rows],[x["A"] for x in xs])
        self.assertEqual(xs[1]["B"]["pick-up"],"p1")
        stats = v.summarize(xs)
        for name,n,hist in zip(v.POLICIES,[2,14,18],[[18,2,0,0,0],[9,8,3,0,0],[7,9,3,1,0]]):
            p = stats["policies"][name]
            self.assertEqual(p["histogram"],hist)
            self.assertEqual(p["valid"],n)
            self.assertEqual(p["potential_requests"],20+n)
            self.assertEqual(p["complete"],0)
        self.assertEqual(sum(x["valid_before_cap"] for x in xs),1)
        with self.assertRaises(ValueError):
            v.summarize(xs[:-1])
