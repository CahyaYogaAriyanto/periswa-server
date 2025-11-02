from app.db.connect import SupabaseClient
import io
import numpy as np
from PIL import Image
from datetime import datetime
import os

class StorageService:
    def __init__(self):
        self.client = SupabaseClient().get_client()
        self.student_bucket = "studentimage"
        self.attendance_bucket = "inference"
        self._create_buckets_if_not_exist()
    
    def _create_buckets_if_not_exist(self):
        """Membuat bucket jika belum ada saat service diinisialisasi."""
        try:
            buckets = self.client.storage.list_buckets()
            bucket_names = [b.name for b in buckets]
            
            if self.student_bucket not in bucket_names:
                self.client.storage.create_bucket(self.student_bucket, {"public": True})
                print(f"✅ Bucket '{self.student_bucket}' berhasil dibuat.")
            
            if self.attendance_bucket not in bucket_names:
                self.client.storage.create_bucket(self.attendance_bucket, {"public": True})
                print(f"✅ Bucket '{self.attendance_bucket}' berhasil dibuat.")
        except Exception as e:
            print(f"❌ Gagal memeriksa atau membuat bucket: {e}")
            # Tergantung pada kebutuhan, Anda bisa melempar exception di sini
            # raise

    def upload_student_photo(self, student_id: str, photo_bytes: bytes, photo_index: int):
        """
        Upload foto siswa ke Supabase Storage
        
        Args:
            student_id: ID siswa
            photo_bytes: Binary data foto
            photo_index: Index foto (1, 2, 3, ...)
        
        Returns:
            storage_path: Path file di storage
        """
        file_extension = "jpg"
        storage_path = f"{student_id}/photo_{photo_index}.{file_extension}"
        
        try:
            response = self.client.storage.from_(self.student_bucket).upload(
                path=storage_path,
                file=photo_bytes,
                file_options={"content-type": "image/jpeg"}
            )
            
            print(f"✅ Uploaded: {storage_path}")
            return storage_path
            
        except Exception as e:
            print(f"❌ Upload error: {str(e)}")
            raise
    
    def download_student_photo(self, storage_path: str):
        """
        Download foto siswa dari Supabase Storage
        
        Returns:
            bytes: Binary data foto
        """
        try:
            response = self.client.storage.from_(self.student_bucket).download(storage_path)
            return response
            
        except Exception as e:
            print(f"❌ Download error: {str(e)}")
            return None
    
    def get_public_url(self, bucket: str, storage_path: str):
        """Get public URL untuk foto"""
        response = self.client.storage.from_(bucket).get_public_url(storage_path)
        return response
    
    def upload_attendance_photo(self, student_id: int, photo_bytes: bytes):
        """Upload foto presensi"""
        now = datetime.now()
        storage_path = f"{now.year}/{now.month:02d}/{now.strftime('%Y%m%d_%H%M%S')}_student_{student_id}.jpg"
        
        try:
            response = self.client.storage.from_(self.attendance_bucket).upload(
                path=storage_path,
                file=photo_bytes,
                file_options={"content-type": "image/jpeg"}
            )
            
            return storage_path
            
        except Exception as e:
            print(f"❌ Upload attendance error: {str(e)}")
            raise
    
    def delete_student_photos(self, student_id: str):
        """Hapus semua foto siswa"""
        try:
            files = self.client.storage.from_(self.student_bucket).list(student_id)
            
            file_paths = [f"{student_id}/{file['name']}" for file in files]
            
            if file_paths:
                self.client.storage.from_(self.student_bucket).remove(file_paths)
                print(f"✅ Deleted {len(file_paths)} files for student {student_id}")
            
        except Exception as e:
            print(f"❌ Delete error: {str(e)}")