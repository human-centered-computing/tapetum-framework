"""The additional RetinexNet-Dataset option for the existing Colab Dataset Manager."""
from pathlib import Path
import shutil
import json
import subprocess
import sys
import tempfile
import importlib.util

# START — Changed by Murat Delen
# Title: Assemble the original RetinexNet training dataset in one selection
# Description: Reuse the existing catalog and GUI; preserve both source datasets and
# the 15 real evaluation pairs. Download author archives only when the local/Drive
# backup is absent. Guard the current dataset until a replacement verifies.
KEY = "RetinexNet-Dataset"
URLS = {
    "LOL": "https://drive.google.com/file/d/157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB/view",
    "RAISE": "https://drive.google.com/file/d/1G6fi9Kiu7CDnW2Sh7UQ5ikvScRv8Q14F/view",
}
SYN_FILENAME = "RetinexNet-RAISE-Synthetic-BrighteningTrain.zip"

class RegisteredDownloadUnavailable(RuntimeError):
    pass

def progress(message):
    print(message.replace(",", "."),flush=True)

def friendly_error(e):
    # Display known Turkish messages; preserve unexpected low-level exceptions for debugging only.
    msg=str(e)
    if isinstance(e, PermissionError):return "Klasöre erişim izni yok. Drive bağlantısını ve seçilen yolu kontrol edin."
    if isinstance(e, FileNotFoundError) and getattr(e,"filename",None):return f"Beklenen dosya bulunamadı: {Path(e.filename).name}. Yüklemenin tamamlandığını ve kaynağı kontrol edin."
    if isinstance(e, OSError) and getattr(e,"errno",None)==28:return "Colab veya Drive disk alanı yetersiz. Yer açtıktan sonra yeniden deneyin."
    if isinstance(e, (ValueError, FileExistsError, RegisteredDownloadUnavailable)) and any(c in msg for c in "çğıöşüÇĞİÖŞÜ"):return msg
    return f"İşlem tamamlanamadı ({type(e).__name__}). Kaynak bağlantısını ve dosyaları kontrol edip tekrar deneyin. Mevcut veri silinmedi."

def fetch_archive(url, target, source, preparer):
    target = Path(target)
    if target.exists():
        preparer.verify_zip(target, source)
        return target
    if importlib.util.find_spec("gdown") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
    import gdown
    temp = target.with_suffix(".partial")
    if temp.exists():
        raise FileExistsError(f"Önceki indirme yarım kalmış: {temp.name}. Dosya korundu; yarım indirmeyi kontrol edin.")
    try:
        result = gdown.download(url=url,output=str(temp),quiet=False,fuzzy=True)
    except Exception as exc:
        raise RegisteredDownloadUnavailable(f"{source}: kayıtlı indirme bağlantısına ulaşılamadı. Drive yedeği kullanılabilir.") from exc
    if not result:
        raise RegisteredDownloadUnavailable(f"{source}: kayıtlı kaynak indirilemedi. Drive yedeğini kontrol edin.")
    preparer.verify_zip(temp,source)
    temp.rename(target)
    return target

def restore_combined(backup, staged, preparer):
    """Restore only a complete split backup, checking each image against the manifest."""
    backup=Path(backup)
    manifest=backup/"manifest.json"
    archives=[backup/f"RetinexNet-Dataset-{role}.zip" for role in ("Low","Normal")]
    if not manifest.is_file() or not all(p.is_file() for p in archives):
        return False
    report=json.loads(manifest.read_text())
    if report.get("name")!=KEY or report.get("counts")!={"train":1485,"test":15,"train_lol":485,"train_raise":1000}:
        raise ValueError("Drive yedeğinin veri seti bilgisi beklenen 1.485 eğitim ve 15 test çiftiyle uyuşmuyor.")
    print("Hazır birleşik Drive yedeği doğrulanıyor (Low ve Normal arşivleri).",flush=True)
    for archive in archives:
        preparer.unpack(archive,staged,progress=progress)
    extracted=staged/KEY
    rows=report["pairs"]
    if len(rows)!=1500 or len({(r["split"],r["file"]) for r in rows})!=1500:
        raise ValueError("Drive yedeğinde çift listesi eksik veya yinelenen kayıt var.")
    expected=set()
    for i,row in enumerate(rows,1):
        split,name=row["split"],row["file"]
        if split not in ("Train","Test") or Path(name).name!=name: raise ValueError("Drive yedeğinin doğrulama dosyasında geçersiz görüntü yolu var.")
        if split=="Test" and row["source"]!="LOL":raise ValueError("Test bölümünde sentetik görüntü bulundu. Bu veri setinin testinde yalnız LOL kullanılmalı.")
        for role,key in (("Low","low_sha256"),("Normal","normal_sha256")):
            image=extracted/split/role/name
            expected.add(image)
            if preparer.digest(image)!=row[key]: raise ValueError(f"Drive yedeğindeki görüntü eksik veya farklı: {name}. Yedeği kontrol edin.")
        if i%100==0 or i==len(rows):progress(f"Drive yedeği doğrulanıyor: {i:,}/{len(rows):,} çift.")
    if expected!=set(extracted.rglob("*.png")):raise ValueError("Drive yedeğinde fazladan görüntü var. Orijinal dosyalar korundu.")
    shutil.copyfile(manifest,extracted/"manifest.json")
    return extracted

def finalize(ns,target,staged,force):
    print("4/4: Son veri kontrolü yapılıyor ve Colab kayıt yeri hazırlanıyor.",flush=True)
    check=ns["validate_dataset"](KEY,root_override=staged,verbose=False)
    if not check["valid"]: raise ValueError("Beklenen eğitim/test çiftleri doğrulanamadı. Mevcut dosyalar korunuyor; veri bilgilerini kontrol edin.")
    if target.exists():
        if not force:raise FileExistsError("Colab’da RetinexNet-Dataset klasörü zaten var. Mevcut klasör korundu; yenisiyle değiştirmek için “Sil ve yeniden oluştur” seçeneğini işaretleyip “Colab’a al” düğmesine basın.")
        saved=ns["backup_invalid_dataset"](KEY)
    else:saved=None
    try:staged.rename(target)
    except BaseException:
        if saved is not None and not target.exists():saved.rename(target)
        raise
    row=ns["base_info_row"](KEY)
    row.update(check)
    row.update({"status":"ready","checked_at":ns["now_iso"](),"notes":"485 LOL-v1 ve 1.000 BrighteningTrain eğitim çifti; 15 LOL-v1 test çifti."})
    ns["upsert_info_row"](KEY,row)
    print(f"✅ Veri seti Colab’da hazır: 1.485 eğitim ve 15 test çifti (3.000 görüntü).\nKayıt yeri: {target}\nℹ️ Drive’daki kaynak dosyalar değiştirilmedi.",flush=True)
    return target

def install(ns, preparer, source_type, drive_path=None, uploads=(), force=False):
    root = Path(ns["DATASETS_ROOT"])
    target = root/KEY
    if target.exists() and not force and ns["validate_dataset"](KEY,verbose=False)["valid"] and (target/"manifest.json").is_file():
        print("RetinexNet-Dataset zaten hazır; yeniden indirme yapılmadı.",flush=True)
        return target
    cache=root.parent/"_work"/"retinex-dataset"
    cache.mkdir(parents=True,exist_ok=True)
    print("1/4: LOL-v1 ve BrighteningTrain kaynakları hazırlanıyor.",flush=True)
    lol = root/"LOL-v1"
    syn = cache/SYN_FILENAME
    backup=None
    if source_type=="Drive":
        ns["connect_drive"]()
        backup=ns["safe_drive_path"](drive_path or (Path(ns["DRIVE_BASE"])/"datasets"))
    elif Path("/content/drive/MyDrive").is_dir():
        backup=Path(ns["DRIVE_BASE"])/"datasets"
    if backup is not None and source_type!="Bilgisayardan yükle":
        with tempfile.TemporaryDirectory(prefix=".retinex-restore-",dir=root) as td:
            restored=restore_combined(backup/KEY,Path(td),preparer)
            if restored:
                return finalize(ns,target,restored,force)
    if source_type=="Bilgisayardan yükle":
        by_source={}
        for path in map(Path,uploads):
            for key in URLS:
                try: preparer.verify_zip(path,key)
                except ValueError: continue
                if key in by_source: raise ValueError(f"{key} arşivi iki kez seçildi. Her kaynaktan bir dosya yükleyin.")
                by_source[key]=path
        if set(by_source)!=set(URLS):
            raise ValueError("İki özgün arşivi seçin: LOLdataset.zip ve BrighteningTrain.zip.")
        lol=by_source["LOL"]; syn=by_source["RAISE"]
    else:
        # Cache and user's existing authorized backup take priority over public downloads.
        if not (lol/"Train").is_dir():
            if backup is not None and (backup/"LOL-v1"/"Train").is_dir():
                print("LOL-v1: mevcut Drive yedeği.",flush=True)
                lol=backup/"LOL-v1"
            else:
                print("LOL-v1: yazarın özgün arşivi indiriliyor.",flush=True)
                lol=fetch_archive(URLS["LOL"],cache/"LOLdataset.zip","LOL",preparer)
        if not syn.is_file():
            if backup is not None and (backup/SYN_FILENAME).is_file():
                print("BrighteningTrain: mevcut Drive yedeği.",flush=True)
                syn=backup/SYN_FILENAME
            else:
                print("BrighteningTrain: yazarın özgün arşivi indiriliyor.",flush=True)
                syn=fetch_archive(URLS["RAISE"],syn,"RAISE",preparer)
    preparer.verify_zip(syn,"RAISE")
    print("2/4: Kaynak arşivler açılıyor ve eğitim/test çiftleri kontrol ediliyor.",flush=True)
    with tempfile.TemporaryDirectory(prefix=".retinex-combined-",dir=root) as wd:
        w=Path(wd)
        preparer.unpack(syn,w/"raise",progress=progress)
        syn_root=preparer.find_split(w/"raise",{"brighteningtrain"})
        if lol.is_file():
            preparer.verify_zip(lol,"LOL")
            preparer.unpack(lol,w/"lol",progress=progress)
            lol_root=w/"lol"
            provenance="author_archive_md5_verified"
        else:
            lol_root=lol
            provenance="existing_normalized_backup_not_archive_byte_verified"
        print("3/4: 1.485 eğitim ve 15 test çifti birleştiriliyor.",flush=True)
        staged=w/"combined"
        preparer.prepare(lol_root,syn_root,staged,provenance,progress=progress)
        return finalize(ns,target,staged,force)

def attach(ns, preparer):
    if KEY in ns["DATASETS"]:
        return
    ns["DATASETS"][KEY]={
        "dataset_name":KEY,"variant":"","mode":"paired","local_folder":Path(ns["DATASETS_ROOT"])/KEY,
        "source_type":"retinex_combined","official_page":"https://daooshee.github.io/BMVC2018website/",
        "direct_download_url":URLS["LOL"],"expected_train_low":1485,"expected_train_normal":1485,
        "expected_test_low":15,"expected_test_normal":15,"expected_pair_count":1500,
        "expected_physical_file_count":3000,"unit_type":"pair","requires_manual_download":False,
        "requires_raw_processing":False,"description":"Özgün RetinexNet eğitim kümesi: 485 gerçek LOL-v1 + 1.000 RAISE kaynaklı BrighteningTrain çifti; 15 LOL-v1 test çifti.",
        "download_note":f"LOL: {URLS['LOL']} | BrighteningTrain: {URLS['RAISE']} | RAISE ticari olmayan araştırma lisansı. Ham görüntüler tekrar yayımlanmaz.",
    }
    dropdown=ns["ozel_veri_sec"]; source=ns["ozel_kaynak_sec"]; drive=ns["ozel_drive_veri"]
    url=ns["ozel_kaynak_url"]; btn=ns["ozel_al_btn"]
    old_callback=ns["ozel_veri_colaba_al"]
    def select(change):
        if dropdown.value==KEY:
            source.value="Kayıtlı kaynak"
            drive.value=str(Path(ns["DRIVE_BASE"])/"datasets")
            url.value=URLS["LOL"]
    def on_click(button):
        if dropdown.value!=KEY:
            return old_callback(button)
        with ns["ozel_veri_bilgi"]:
            ns["clear_output"](wait=True)
            buttons=(btn,ns["ozel_bilgi_btn"],ns["ozel_dogrula_btn"])
            for w in buttons: w.disabled=True
            try:
                if source.value=="Bilgisayardan yükle":
                    with tempfile.TemporaryDirectory(prefix="retinex-upload-",dir=ns["WORK_ROOT"]) as td:
                        import os
                        prev=Path.cwd()
                        try:
                            os.chdir(td)
                            uploaded=ns["files"].upload()
                        finally: os.chdir(prev)
                        target=install(ns,preparer,source.value,uploads=[Path(td)/Path(n).name for n in uploaded],force=ns["ozel_yeniden_olustur"].value)
                else:
                    # Title: Fall back to the verified Drive source only when the registered download fails.
                    # Description: An author-side quota must not block an existing authorized backup.
                    try:
                        target=install(ns,preparer,source.value,drive.value,force=ns["ozel_yeniden_olustur"].value)
                    except RegisteredDownloadUnavailable as exc:
                        if source.value!="Kayıtlı kaynak": raise
                        print("ℹ️ Kayıtlı bağlantı kullanılamıyor; mevcut Drive yedeği kontrol ediliyor.",flush=True)
                        target=install(ns,preparer,"Drive",drive.value,force=ns["ozel_yeniden_olustur"].value)
                channels="".join(c for c,w in (("R",ns["ozel_red"]),("G",ns["ozel_green"]),("B",ns["ozel_blue"])) if w.value)
                final=ns["ozel_dataset_olustur"](KEY,target,channels)
                print(f"✅ Kullanılacak veri seti: {final}",flush=True)
            except Exception as e:
                print(f"❌ Veri seti hazırlanamadı. {friendly_error(e)}",flush=True)
            finally:
                for w in buttons: w.disabled=False
    # Title: Prioritize the combined RetinexNet dataset
    # Description: Keep the full catalog but make the paper dataset the first, selected option.
    # dropdown.options=[(k if k!=KEY else "RetinexNet Dataset (LOL-v1 + BrighteningTrain)",k) for k in ns["DATASETS"]]
    dropdown.options=[("RetinexNet Dataset (LOL-v1 + BrighteningTrain)",KEY)]+[(k,k) for k in ns["DATASETS"] if k!=KEY]
    dropdown.observe(select,names="value")
    dropdown.value=KEY
    select(None)
    ns["ozel_veri_bilgileri"]()
    btn.on_click(old_callback,remove=True)
    btn.on_click(on_click)
    print("ℹ️ RetinexNet-Dataset seçildi. Verileri almak için “Colab’a al” düğmesine basın.",flush=True)
# END — Changed by Murat Delen
