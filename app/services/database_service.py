from app.db.connect import SupabaseClient
import numpy as np
import pickle
from typing import List, Tuple, Optional
import json
from datetime import datetime


class DatabaseService:
    def __init__(self):
        self.client = SupabaseClient().get_client()

    def create_student(self, student_number: str, name: str, id_kelas: str, birth_date: str):
        """
        Buat record siswa baru
        
        Returns:
            int: student_id
        """
        
        try:
            response = self.client.table("student").insert({
                "student_nisn": student_number,
                "student_name": name,
                "id_kelas": id_kelas,
                "student_birth_date": birth_date
            }).execute()
            print(response)
            
            student_id = response.data[0]['student_id']
            print(f"✅ Student created: {student_id}")
            return student_id
            
        except Exception as e:
            print(f"❌ Error creating student: {str(e)}")
            raise
    
    def save_embedding(self, student_id: int, embedding: np.ndarray, storage_path: str):
        """
        Save face embedding ke database
        
        Args:
            student_id: ID siswa
            embedding: numpy array embedding
            storage_path: path foto di storage
        """
        try:
            # Convert numpy array to a Python list for JSON storage
            embedding_list = embedding.tolist()
            
            response = self.client.table("face_embeddings").insert({
                "student_id": student_id,
                "embedding": embedding_list,  
                "storage_path": storage_path
            }).execute()
            
            print(f"✅ Embedding saved for student {student_id}")
            
        except Exception as e:
            print(f"❌ Error saving embedding: {str(e)}")
            raise
    
    def get_student_by_id(self, student_id: int):
        """Get student info by ID"""
        response = self.client.table("student").select("*").eq("student_id", student_id).execute()
        
        if response.data:
            return response.data[0]
        return None
    
    def get_student_by_nisn(self, student_nisn: str) -> Optional[dict]:
        """Get student info by NISN."""
        try:
            response = self.client.table("student").select("*").eq("student_nisn", student_nisn).execute()
            if response.data:
                return response.data[0]
            return None
        except Exception as e:
            print(f"❌ Error fetching student by NISN: {str(e)}")
            return None

    def save_attendance(self, student_id: int, confidence: float, photo_path: str):
        """
        Save presensi
        
        Args:
            student_id: ID siswa
            confidence: confidence score (0-1)
            photo_path: path foto presensi di storage
        """
        try:
            from datetime import datetime
            
            # Menggunakan tabel 'attendance' agar konsisten dengan get_attendance_today
            response = self.client.table("attendance").insert({
                "student_id": student_id,
                "attendance_date": datetime.now().date().isoformat(), # Hanya tanggal untuk filter harian
                "confidence": confidence,
                "photo_path": photo_path,
                "status_id": 1, # Asumsi 1 = Hadir
                "created_at": datetime.now().isoformat() # Timestamp lengkap
            }).execute()
            
            print(f"✅ Attendance saved for student {student_id}")
            
        except Exception as e:
            if "duplicate" in str(e).lower():
                print(f"⚠️ Student {student_id} sudah presensi hari ini")
            else:
                print(f"❌ Error saving attendance: {str(e)}")
            raise
    
    def get_attendance_today(self):
        """Get semua presensi hari ini"""
        from datetime import datetime
        
        response = self.client.table("attendance")\
            .select("*, students(student_number, name, class)")\
            .eq("attendance_date", datetime.now().date().isoformat())\
            .execute()
        
        return response.data
    
    def delete_student(self, student_id: int):
        """Hapus siswa (cascade delete embeddings & attendance)"""
        try:
            self.client.table("student").delete().eq("student_id", student_id).execute()
            print(f"✅ Student {student_id} deleted")
            
        except Exception as e:
            print(f"❌ Error deleting student: {str(e)}")
            raise