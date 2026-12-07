# Phase 0 checklist (ทำด้วยตัวเอง)

## 1. Google Earth Engine (~15 นาที)
- [ ] ใช้บัญชี Google ของมหาวิทยาลัย (ถ้ามี) เพื่อให้ผ่านการยืนยันแบบ noncommercial / academic ได้ง่าย
- [ ] สร้าง Cloud project ใหม่ เช่น `sea-flood-3class` ใน Cloud Console
- [ ] เปิด Earth Engine API ให้ project นั้น
- [ ] ลงทะเบียน project เป็น **noncommercial** ที่ `https://code.earthengine.google.com/register?project=<PROJECT-ID>` แล้วตอบแบบสอบถามคุณสมบัติด้วยตัวเอง
- [ ] เลือก tier: **Community (150 EECU-hours/เดือน)** ไม่ต้องผูกบัตร เพียงพอสำหรับ ~20 AOI
- [ ] นำ project ID ไปใส่ใน `configs/config.yaml` → `project.gee_project` และ `gee_asset_root`

## 2. GitHub
- [ ] สร้าง repo (private ไปก่อน) ชื่อ `sea-flood-3class`
- [ ] แตก zip แล้ว push:
      ```
      git init && git add . && git commit -m "Phase 0: scaffold"
      git branch -M main
      git remote add origin https://github.com/<USER>/sea-flood-3class.git
      git push -u origin main
      ```

## 3. Colab
- [ ] เปิด `notebooks/00_setup_colab.ipynb` (File → Open notebook → GitHub)
- [ ] Runtime → Change runtime type → T4 GPU
- [ ] ใส่ `REPO_URL` และ `GEE_PROJECT` แล้วรันทุก cell
- [ ] ผลต้องจบด้วย `PHASE 0 CHECK: PASS`

## 4. ผลลัพธ์ที่ต้องได้ก่อนเข้า Phase 1
- [ ] `outputs/s1_availability_v2.csv` แสดงว่าแต่ละ AOI มีภาพ post ตรงวัน และมีภาพ pre (orbit เดียวกัน) อย่างน้อย 2 ภาพ
- [ ] ส่งไฟล์นี้กลับมาเพื่อเริ่ม Phase 1
