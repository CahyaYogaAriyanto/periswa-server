import datetime
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import uvicorn

from app.services.storage_service import StorageService
from app.services.face_service import FaceService
from app.services.database_service import DatabaseService
from app.services.recognition_service import RecognitionService # New import

app = FastAPI(title="Face Recognition Attendance API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

storage_service = StorageService()
face_service = FaceService(model_name="Facenet512")
db_service = DatabaseService()
recognition_service = RecognitionService(db_service.client, face_service) # New service initialization

@app.post("/api/students/register")
async def register_student(
    request: Request, # Tambahkan parameter Request
    student_number: str = Form(...),
    student_name: str = Form(...),
    id_kelas: str = Form(...),
    student_birth_date: str = Form(...),
    photos: List[UploadFile] = Form(...)
):
    """
    Register siswa baru dengan multiple photos
    
    Flow:
    1. Create student record in the database
    2. Upload photos to Supabase Storage & extract embeddings
    3. Save student data ke database
    4. Save embeddings ke database
    """
    try:
        # --- LOGGING FORM DATA ---
        # Cara ini akan menampilkan data mentah yang dikirim dari frontend
        form_data = await request.form()
        print(f"\n🔄 Registering student: {student_name} ({student_number})")
        print(f"   Received {len(photos)} photos")
        
        if len(photos) < 5:
            raise HTTPException(
                status_code=400,
                detail="Minimal 5 foto diperlukan untuk registrasi"
            )
        
        student_id = db_service.create_student(student_number, student_name, str(id_kelas), student_birth_date)
        
        successful = 0
        failed = 0
        failed_photos = []
        
        for idx, photo in enumerate(photos, 1):
            try:
                photo_bytes = await photo.read()
                
                storage_path = storage_service.upload_student_photo(
                    str(student_id), 
                    photo_bytes, 
                    idx
                )
                
                embedding = face_service.extract_embedding_from_bytes(photo_bytes)
                
                if embedding is None:
                    failed += 1
                    failed_photos.append(photo.filename)
                    print(f"   ❌ No face detected: {photo.filename}")
                    continue
                
                db_service.save_embedding(student_id, embedding, storage_path)
                
                successful += 1
                print(f"   ✅ Processed: {photo.filename}")
                
            except Exception as e:
                failed += 1
                failed_photos.append(photo.filename)
                print(f"   ❌ Error processing {photo.filename}: {str(e)}")
        
        # Reload embeddings database after new student registration
        recognition_service.reload_embeddings_database()

        if successful < 3:
            db_service.delete_student(student_id)
            storage_service.delete_student_photos(str(student_id))
            recognition_service.reload_embeddings_database() # Ensure in-memory db is also cleaned
            
            raise HTTPException(
                status_code=400,
                detail=f"Gagal: hanya {successful} foto valid. Minimal 3 foto diperlukan."
            )
        
        return {
            "success": True,
            "message": "Siswa berhasil didaftarkan",
            "student_id": student_id,
            "summary": {
                "successful": successful,
                "failed": failed,
                "failed_photos": failed_photos
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/attendance/presence")
async def check_in(photo: UploadFile = File(...)):
    """
    Presensi dengan face recognition
    
    Flow:
    1. Extract embedding dari foto
    2. Compare dengan semua embeddings di database
    3. Find best match
    4. Save attendance jika match
    """
    
    try:
        print("\n🔍 Processing attendance check-in...")
        
        photo_bytes = await photo.read()
        
        # Use the new recognition service
        recognition_result = recognition_service.recognize_from_bytes(
            photo_bytes,
            threshold=0.6
        )

        if not recognition_result['success'] and recognition_result['message'] == "Embedding database not loaded or empty":
            raise HTTPException(
                status_code=500, # Changed to 500 as it's a server-side data issue
                detail="Sistem pengenalan wajah belum siap. Database embedding kosong atau gagal dimuat."
            )
        
        if not recognition_result['success']:
            # If no match found, return the message from recognition service
            return {
                "success": False,
                "message": recognition_result['message'],
                "best_similarity": recognition_result.get('best_similarity', 0)
            }
        
        student_id = recognition_result['student_id']
        confidence = recognition_result['confidence']
        
        # Log total embeddings loaded by the recognition service
        if recognition_service.embeddings_db and recognition_service.embeddings_db['embeddings'] is not None:
            print(f"   Comparing with {len(recognition_service.embeddings_db['embeddings'])} embeddings...")
        else:
            print("   Recognition service database is empty or not loaded.")

        print(f"   ✅ Matched: Student ID {student_id} ({confidence*100:.2f}%)")
        
        student = db_service.get_student_by_id(student_id)
        
        return {
            "success": True,
            "message": "Berhasil Mendeteksi Wajah",
            "student": {
                "id": student['student_id'],
                "student_number": student['student_nisn'],
                "name": student['student_name'],
                "class": student['id_kelas'],
            },
            "confidence": round(confidence * 100, 2),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error during attendance check-in: {str(e)}") # Added more specific logging
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/embeddings/reload")
async def reload_embeddings():
    """
    Endpoint to manually trigger a reload of the face embeddings database.
    Useful after adding new students to ensure the recognition service has the latest data.
    """
    try:
        print("\n🔄 Reloading face embeddings database...")
        success = recognition_service.reload_embeddings_database()
        if success:
            return {"success": True, "message": "Face embeddings database reloaded successfully."}
        else:
            raise HTTPException(status_code=500, detail="Failed to reload face embeddings database.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reloading embeddings: {str(e)}")


@app.get("/api/students")
async def get_students():
    """Get semua siswa untuk web admin"""
    try:
        response = db_service.client.table("student")\
            .select("*")\
            .execute()
            # .select("*, face_embeddings(count)")\
        
        students = []
        for student in response.data:
            # embedding_count = len(student.get('face_embeddings', []))
            
            students.append({
                "student_id": student['student_id'],
                "student_nisn": student['student_nisn'],
                "student_name": student['student_name'],
                "id_kelas": student['id_kelas'],
                "student_birth_date": student['student_birth_date'],
                # "photo_count": embedding_count,
            })

        return {"students": students}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/attendance/today")
async def get_attendance_today():
    """Get presensi hari ini"""
    try:
        attendance_list = db_service.get_attendance_today()
        
        return {
            "date": attendance_list[0]['attendance_date'] if attendance_list else None,
            "total": len(attendance_list),
            "attendance": attendance_list
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/students/{student_id}")
async def delete_student(student_id: int):
    """Hapus siswa"""
    try:
        storage_service.delete_student_photos(str(student_id))
        
        db_service.delete_student(student_id)
        
        # After deleting a student, the embeddings database might be outdated.
        # Reload it to ensure consistency.
        recognition_service.reload_embeddings_database()

        return {
            "success": True,
            "message": f"Siswa ID {student_id} berhasil dihapus"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {
        "message": "Face Recognition Attendance API",
        "version": "1.0.0",
        "status": "running"
    }