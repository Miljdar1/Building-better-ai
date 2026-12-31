import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import installer as i

def string(s):
    b=s.encode()
    return struct.pack("<Q",len(b))+b

def first(path,arch="nemochonk"):
    path.write_bytes(b"GGUF"+struct.pack("<IQQ",3,1,1)+string("general.architecture")+struct.pack("<I",8)+string(arch))

def later(path,index=1,count=2):
    path.write_bytes(b"GGUF"+struct.pack("<IQQ",3,1,3)+
                     string("split.no")+struct.pack("<IH",2,index)+
                     string("split.tensors.count")+struct.pack("<Ii",5,2)+
                     string("split.count")+struct.pack("<IH",2,count))

class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.base=Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def fixtures(self):
        a=self.base/"x-00001-of-00002.gguf";b=self.base/"x-00002-of-00002.gguf";m=self.base/"mtp.gguf"
        first(a);later(b);first(m)
        # Same layout as the production manifest, but tiny controlled fixtures.
        manifest={"files":[{"path":f.name,"bytes":f.stat().st_size,"sha256":i.sha256(f)} for f in (a,b,m)]}
        return a,b,m,manifest
    def test_pinned_patch(self): self.assertEqual(i.sha256(i.PATCH),i.PATCH_SHA)
    def test_manifest_pinned(self):
        self.assertRegex(i.MANIFEST["revision"],r"^[0-9a-f]{40}$")
        self.assertEqual(sum(x["bytes"] for x in i.MANIFEST["files"]),61555252480)
        for x in i.MANIFEST["files"]:
            self.assertRegex(x["sha256"],r"^[0-9a-f]{64}$")
    def test_custom_mode_removed(self):
        with self.assertRaises(SystemExit): i.parser().parse_args(["--mode","custom"])
    def test_no_custom_repo_arg(self):
        with self.assertRaises(SystemExit): i.parser().parse_args(["--repo","other/repo"])
    def test_header_wrong_arch(self):
        p=self.base/"test.gguf";first(p,"other")
        with self.assertRaises(i.InstallError):i.validate_gguf(p)
    def test_header_truncated(self):
        p=self.base/"test.gguf";p.write_bytes(b"GGUF")
        with self.assertRaises(i.InstallError):i.validate_gguf(p)
    def test_header_huge_string(self):
        p=self.base/"test.gguf";p.write_bytes(b"GGUF"+struct.pack("<IQQQ",3,1,1,2**63))
        with self.assertRaises(i.InstallError):i.validate_gguf(p)
    def test_existing_exact_match(self):
        a,b,m,manifest=self.fixtures()
        with patch.object(i,"MANIFEST",manifest):
            self.assertEqual(i.existing_files(str(a),str(m),lambda _:None),(a,m))
    def test_existing_mtp_mandatory(self):
        a,b,m,manifest=self.fixtures()
        with patch.object(i,"MANIFEST",manifest),self.assertRaises(i.InstallError): i.existing_files(str(a),None)
    def test_existing_missing_shard(self):
        a,b,m,manifest=self.fixtures();b.unlink()
        with patch.object(i,"MANIFEST",manifest),self.assertRaises(i.InstallError): i.existing_files(str(a),str(m))
    def test_existing_wrong_name(self):
        a,b,m,manifest=self.fixtures();new=a.with_name("other.gguf");a.rename(new)
        with patch.object(i,"MANIFEST",manifest),self.assertRaises(i.InstallError):i.existing_files(str(new),str(m))
    def test_existing_wrong_size(self):
        a,b,m,manifest=self.fixtures();a.write_bytes(a.read_bytes()+b"bad")
        with patch.object(i,"MANIFEST",manifest),self.assertRaisesRegex(i.InstallError,"Size mismatch"):
            i.existing_files(str(a),str(m))
    def test_existing_same_size_wrong_hash(self):
        a,b,m,manifest=self.fixtures()
        # Alter tensor count while preserving magic, valid header and total size.
        data=bytearray(a.read_bytes());data[8]=2;a.write_bytes(data)
        with patch.object(i,"MANIFEST",manifest),self.assertRaisesRegex(i.InstallError,"SHA-256 mismatch"):
            i.existing_files(str(a),str(m),lambda _:None)
    def test_existing_wrong_mtp_hash(self):
        a,b,m,manifest=self.fixtures()
        data=bytearray(m.read_bytes());data[8]=2;m.write_bytes(data)
        with patch.object(i,"MANIFEST",manifest),self.assertRaisesRegex(i.InstallError,"SHA-256 mismatch"):
            i.existing_files(str(a),str(m),lambda _:None)
    def test_wrong_secondary_index(self):
        p=self.base/"x-00002-of-00002.gguf";later(p,index=0)
        with self.assertRaises(i.InstallError):i.validate_gguf(p)
    def test_root_owned_only(self):
        unrelated=self.base/"unrelated";unrelated.mkdir()
        sentinel=unrelated/"keep";sentinel.write_text("unchanged")
        with self.assertRaises(i.InstallError):i.prepare_root(str(unrelated))
        self.assertEqual(sentinel.read_text(),"unchanged")
        root=self.base/"new";self.assertEqual(i.prepare_root(str(root)),root)
        self.assertEqual(i.prepare_root(str(root)),root)
    def test_symlink_root(self):
        link=self.base/"link";link.symlink_to(self.base,target_is_directory=True)
        with self.assertRaises(i.InstallError):i.prepare_root(str(link))
    def test_launcher_quotes_and_context(self):
        exe=self.base/"gufo 'test' $(false)";model=self.base/"model 'test' $(false).gguf";mtp=self.base/"mtp.gguf"
        i.make_launcher(self.base,exe,model,mtp,32768)
        script=self.base/"start.sh"
        subprocess.run(["bash","-n",script],check=True)
        self.assertIn("127.0.0.1",script.read_text())
        self.assertIn("32768|65536|131072|196608",script.read_text())
        self.assertIn("--mtp-model",script.read_text())
        self.assertEqual(script.stat().st_mode & 0o777,0o700)
    def test_install_low_memory_does_not_write(self):
        root=self.base/"not-created";c=i.parser().parse_args(["--install-dir",str(root),"--accept-license"])
        with patch.object(i,"platform_check",return_value={"MemAvailable":i.GIB}),self.assertRaises(i.InstallError):
            i.install(c,lambda _:None)
        self.assertFalse(root.exists())
    def test_license_required_before_write(self):
        root=self.base/"not-created";c=i.parser().parse_args(["--install-dir",str(root)])
        with patch.object(i,"platform_check",return_value={"MemAvailable":100*i.GIB}),self.assertRaises(i.InstallError):
            i.install(c,lambda _:None)
        self.assertFalse(root.exists())
    def test_invalid_mode_fails_before_write(self):
        root=self.base/"not-created";c=i.parser().parse_args(["--install-dir",str(root),"--accept-license"]);c.mode="custom"
        with patch.object(i,"platform_check",return_value={"MemAvailable":100*i.GIB}),self.assertRaises(i.InstallError):
            i.install(c,lambda _:None)
        self.assertFalse(root.exists())
    def test_failed_smoke_no_launcher(self):
        root=self.base/"managed";c=i.parser().parse_args(["--install-dir",str(root),"--accept-license"])
        events=[]
        with patch.object(i,"platform_check",return_value={"MemAvailable":100*i.GIB}), \
             patch.object(i,"ensure_space"),patch.object(i,"dependencies",side_effect=lambda *a:events.append("deps")), \
             patch.object(i,"build",side_effect=lambda *a:(events.append("build"),Path("/test/gufo"))[1]), \
             patch.object(i,"model_download",side_effect=lambda *a:(events.append("download"),(Path("/test/model.gguf"),Path("/test/mtp.gguf")))[1]), \
             patch.object(i,"smoke_test",side_effect=i.InstallError("inference failed")),self.assertRaises(i.InstallError):
            i.install(c,lambda _:None)
        self.assertEqual(events,["deps","build","download"])
        self.assertFalse((root/"start.sh").exists())
        self.assertFalse((root/"installation.json").exists())

if __name__=="__main__":unittest.main()
