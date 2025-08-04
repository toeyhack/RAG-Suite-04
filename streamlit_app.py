# streamlit_app.py

import streamlit as st
import requests
import json
import os

# --- Configuration ---
# *** สำคัญ: ต้องแน่ใจว่า URL นี้ถูกต้องและ FastAPI backend กำลังทำงานอยู่ ***
FASTAPI_BASE_URL = os.getenv("FASTAPI_BASE_URL", "http://10.10.32.78:8002")

st.set_page_config(
    page_title="Thai RAG System PoC",
    page_icon="🤖",
    layout="centered"
)

st.title("FrontEnd RAG System V3")
st.markdown("---")

# --- API Key Input (Centralized) ---
st.sidebar.header("การตั้งค่า API Key")
st.sidebar.markdown("กรุณาใส่ API Key ของคุณเพื่อใช้งาน RAG API")
api_key = st.sidebar.text_input(
    "API Key",
    type="password",
    help="Key ที่ใช้สำหรับยืนยันตัวตนกับ RAG Backend (จากไฟล์ api_keys.json)"
)

# --- Helper function for downloading documents ---
def download_document(document_id, api_key):
    """
    Downloads a document from the FastAPI backend and returns its content.
    This function handles the API Key authentication.
    """
    if not document_id or not api_key:
        return None, None
        
    download_url = f"{FASTAPI_BASE_URL}/download_document/{document_id}"
    headers = {"x-api-key": api_key}
    
    try:
        response = requests.get(download_url, headers=headers)
        response.raise_for_status()  # Raises an error for bad responses (4xx or 5xx)
        return response.content, response.headers.get("content-type")
    except requests.exceptions.RequestException as e:
        st.error(f"เกิดข้อผิดพลาดในการดาวน์โหลดเอกสาร: {e}")
        return None, None

# --- 1. Document Ingestion Section ---
st.header("1. อัปโหลดเอกสาร (Ingest Document)")
st.write("อัปโหลดไฟล์ PDF, DOCX, หรือ TXT เพื่อเพิ่มข้อมูลเข้าสู่ระบบ RAG")

uploaded_file = st.file_uploader(
    "เลือกไฟล์เอกสาร",
    type=["pdf", "docx", "txt", "md"],
    help="รองรับไฟล์ .pdf, .docx, .txt, .md"
)

metadata_input = st.text_input(
    "Metadata (JSON Format, Optional)",
    value='{"document_type": "general"}',
    help='ใส่ข้อมูลเพิ่มเติมในรูปแบบ JSON เช่น `{"document_type": "นโยบาย", "source": "HR_Policy_Manual"}`'
)

if st.button("อัปโหลดและประมวลผล", key="upload_button"):
    if not api_key:
        st.error("กรุณาใส่ API Key ก่อนอัปโหลดเอกสาร")
    elif uploaded_file is None:
        st.warning("กรุณาเลือกไฟล์เอกสารก่อนอัปโหลด")
    else:
        try:
            files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            headers = {"x-api-key": api_key}

            try:
                json_metadata = json.loads(metadata_input)
            except json.JSONDecodeError:
                st.error("Metadata ไม่ถูกต้อง กรุณาใส่ในรูปแบบ JSON ที่ถูกต้อง")
                st.stop()

            data = {'metadata': metadata_input}

            with st.spinner("กำลังอัปโหลดและประมวลผลเอกสาร..."):
                response = requests.post(f"{FASTAPI_BASE_URL}/ingest", files=files, data=data, headers=headers)

            if response.status_code == 200:
                st.success(f"อัปโหลดสำเร็จ: {response.json().get('message', 'เอกสารถูกประมวลผลแล้ว')}")
                st.json(response.json())
            else:
                st.error(f"เกิดข้อผิดพลาดในการอัปโหลด: {response.status_code}")
                st.error(response.json().get("detail", "ไม่ทราบสาเหตุของข้อผิดพลาด"))
                st.json(response.json())
        except requests.exceptions.ConnectionError:
            st.error(f"ไม่สามารถเชื่อมต่อกับ FastAPI Backend ได้ กรุณาตรวจสอบว่า Backend กำลังทำงานอยู่ที่ {FASTAPI_BASE_URL} หรือไม่")
        except Exception as e:
            st.error(f"เกิดข้อผิดพลาดที่ไม่คาดคิด: {e}")

st.markdown("---")

# --- 2. Chat with RAG Section ---
st.header("2. สนทนากับระบบ RAG")
st.write("พิมพ์คำถามของคุณเพื่อรับคำตอบจากข้อมูลที่ถูกประมวลผล")

query_input = st.text_area(
    "คำถามของคุณ",
    placeholder="ตัวอย่าง: 'สรรพคุณของขมิ้นชันมีอะไรบ้าง?' หรือ 'เงื่อนไขการลาป่วยมีอะไรบ้าง?'",
    height=100
)

col1, col2 = st.columns([1, 1])

with col1:
    filters_input = st.text_input(
        "Filters (JSON Format, Optional)",
        value='{}',
        help='ใส่ Filter เพื่อจำกัดการค้นหา เช่น `{"document_type": "สมุนไพร"}` หรือ `{"herb_name": "มะนาว"}`'
    )
with col2:
    top_k_input = st.number_input(
        "Top K Chunks",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
        help="จำนวน Context Chunk ที่จะดึงมาช่วยในการตอบ"
    )

if st.button("ถาม RAG", key="query_button"):
    if not api_key:
        st.error("กรุณาใส่ API Key ก่อนถามคำถาม")
    elif not query_input:
        st.warning("กรุณาใส่คำถามของคุณ")
    else:
        try:
            headers = {"x-api-key": api_key, "Content-Type": "application/json"}

            try:
                json_filters = json.loads(filters_input)
            except json.JSONDecodeError:
                st.error("Filters ไม่ถูกต้อง กรุณาใส่ในรูปแบบ JSON ที่ถูกต้อง")
                st.stop()

            payload = {
                "query": query_input,
                "filters": json_filters,
                "top_k": top_k_input
            }

            with st.spinner("กำลังค้นหาและสร้างคำตอบ..."):
                response = requests.post(f"{FASTAPI_BASE_URL}/query", json=payload, headers=headers)

            if response.status_code == 200:
                result = response.json()
                st.subheader("คำตอบ:")
                st.success(result.get("answer", "ไม่มีคำตอบ"))

                st.subheader("แหล่งข้อมูลที่เกี่ยวข้อง:")
                sources_with_links = result.get("relevant_sources_with_links")
                if sources_with_links:
                    st.info("💡 คลิกปุ่มเพื่อดาวน์โหลดเอกสารต้นฉบับ")
                    for source in sources_with_links:
                        filename = source.get("filename")
                        document_id = source.get("document_id")

                        # ตรวจสอบว่ามี document_id และ filename ก่อนที่จะดำเนินการ
                        if document_id and filename:
                            with st.spinner(f"กำลังเตรียมไฟล์: {filename}..."):
                                file_content, mime_type = download_document(document_id, api_key)
                            
                            if file_content:
                                st.download_button(
                                    label=f"📥 {filename}",
                                    data=file_content,
                                    file_name=filename,
                                    mime=mime_type,
                                    key=f"download_{document_id}"
                                )
                            else:
                                st.warning(f"ไม่สามารถดาวน์โหลดไฟล์ {filename} ได้")
                        else:
                            # Fallback หากข้อมูลไม่สมบูรณ์
                            st.markdown(f"- **{filename}** (ไม่สามารถดาวน์โหลดได้ เนื่องจากข้อมูลไม่สมบูรณ์)")
                elif result.get("relevant_sources"):
                    for source in result["relevant_sources"]:
                        st.markdown(f"- {source}")
                else:
                    st.info("ไม่พบแหล่งข้อมูลที่เกี่ยวข้อง")
            else:
                st.error(f"เกิดข้อผิดพลาดในการสอบถาม: {response.status_code}")
                st.error(response.json().get("detail", "ไม่ทราบสาเหตุของข้อผิดพลาด"))
                st.json(response.json())
        except requests.exceptions.ConnectionError:
            st.error(f"ไม่สามารถเชื่อมต่อกับ FastAPI Backend ได้ กรุณาตรวจสอบว่า Backend กำลังทำงานอยู่ที่ {FASTAPI_BASE_URL} หรือไม่")
        except Exception as e:
            st.error(f"เกิดข้อผิดพลาดที่ไม่คาดคิด: {e}")

st.markdown("---")

# --- 3. Delete Document Section ---
st.header("3. ลบเอกสาร (Delete Document)")
st.write("ระบุชื่อไฟล์ที่ต้องการลบข้อมูลทั้งหมดออกจากระบบ (เช่น: `example.pdf`)")

filename_to_delete = st.text_input(
    "ชื่อไฟล์ที่ต้องการลบ",
    placeholder="ตัวอย่าง: my_policy_v1.pdf",
    key="delete_filename_input"
)

if st.button("ลบข้อมูลจากไฟล์นี้", key="delete_button"):
    if not api_key:
        st.error("กรุณาใส่ API Key ก่อนลบเอกสาร")
    elif not filename_to_delete:
        st.warning("กรุณาใส่ชื่อไฟล์ที่ต้องการลบ")
    else:
        try:
            headers = {"x-api-key": api_key, "Content-Type": "application/json"}
            
            with st.spinner(f"กำลังลบข้อมูลจากไฟล์ {filename_to_delete}..."):
                response = requests.delete(
                    f"{FASTAPI_BASE_URL}/delete_document",
                    headers=headers,
                    data=json.dumps({"filename": filename_to_delete})
                )

            if response.status_code == 200:
                st.success(f"ลบข้อมูลจาก '{filename_to_delete}' สำเร็จ!")
                st.json(response.json())
            else:
                st.error(f"เกิดข้อผิดพลาดในการลบ: {response.status_code}")
                st.error(response.json().get("detail", "ไม่ทราบสาเหตุของข้อผิดพลาด"))
                st.json(response.json())
        except requests.exceptions.ConnectionError:
            st.error(f"ไม่สามารถเชื่อมต่อกับ FastAPI Backend ได้ กรุณาตรวจสอบว่า Backend กำลังทำงานอยู่ที่ {FASTAPI_BASE_URL} หรือไม่")
        except Exception as e:
            st.error(f"เกิดข้อผิดพลาดที่ไม่คาดคิด: {e}")

st.markdown("---")
st.info(f"FastAPI Backend URL: {FASTAPI_BASE_URL}")

