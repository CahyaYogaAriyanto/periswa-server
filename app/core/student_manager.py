# add_new_student.py

import numpy as np
import pickle
import os
from deepface import DeepFace
from datetime import datetime
import shutil

class StudentManager:
    def __init__(self, embeddings_file="embeddings/face_embeddings.pkl"):
        self.embeddings_file = embeddings_file
        self.embeddings_db = self.load_embeddings()
    
    def load_embeddings(self):
        """Load embeddings database"""
        if os.path.exists(self.embeddings_file):
            with open(self.embeddings_file, 'rb') as f:
                return pickle.load(f)
        else:
            return {
                'embeddings': np.array([]),
                'labels': np.array([]),
                'image_paths': []
            }
    
    def save_embeddings(self):
        """Save embeddings database"""
        with open(self.embeddings_file, 'wb') as f:
            pickle.dump(self.embeddings_db, f)
        print(f"✅ Database updated: {len(self.embeddings_db['embeddings'])} total embeddings")
    
    def add_student(self, student_id, images_dir, model_name="Facenet512"):
        """
        Tambahkan siswa baru ke database
        
        Args:
            student_id: ID/nama siswa (misal: "student_6")
            images_dir: Path ke folder berisi foto siswa
            model_name: Model untuk extract embedding
        
        Returns:
            dict: Summary hasil (berhasil, gagal, dll)
        """
        
        print(f"\n🔄 Menambahkan siswa baru: {student_id}")
        
        if student_id in self.embeddings_db['labels']:
            print(f"⚠️  Siswa {student_id} sudah ada di database")
            response = input("Apakah ingin menambahkan foto tambahan? (y/n): ")
            if response.lower() != 'y':
                return None
        
        if not os.path.exists(images_dir):
            print(f"❌ Folder tidak ditemukan: {images_dir}")
            return None
        
        image_files = [f for f in os.listdir(images_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not image_files:
            print(f"❌ Tidak ada foto ditemukan di {images_dir}")
            return None
        
        print(f"📸 Ditemukan {len(image_files)} foto")
        
        new_embeddings = []
        new_labels = []
        new_paths = []
        
        successful = 0
        failed = 0
        failed_images = []
        
        for img_file in image_files:
            img_path = os.path.join(images_dir, img_file)
            
            try:
                embedding_objs = DeepFace.represent(
                    img_path=img_path,
                    model_name=model_name,
                    enforce_detection=True,
                    detector_backend='retinaface'
                )
                
                if embedding_objs:
                    embedding = np.array(embedding_objs[0]["embedding"])
                    
                    new_embeddings.append(embedding)
                    new_labels.append(student_id)
                    new_paths.append(img_path)
                    
                    successful += 1
                    print(f"  ✅ {img_file}")
                
            except Exception as e:
                failed += 1
                failed_images.append(img_file)
                print(f"  ❌ {img_file}: {str(e)}")
        
        if successful == 0:
            print("❌ Tidak ada foto yang berhasil diproses")
            return None
        
        if len(self.embeddings_db['embeddings']) == 0:
            self.embeddings_db['embeddings'] = np.array(new_embeddings)
            self.embeddings_db['labels'] = np.array(new_labels)
            self.embeddings_db['image_paths'] = new_paths
        else:
            self.embeddings_db['embeddings'] = np.vstack([
                self.embeddings_db['embeddings'],
                np.array(new_embeddings)
            ])
            self.embeddings_db['labels'] = np.concatenate([
                self.embeddings_db['labels'],
                np.array(new_labels)
            ])
            self.embeddings_db['image_paths'].extend(new_paths)
        
        self.save_embeddings()
        
        summary = {
            'student_id': student_id,
            'successful': successful,
            'failed': failed,
            'failed_images': failed_images,
            'total_embeddings': len(self.embeddings_db['embeddings'])
        }
        
        print(f"\n📊 Summary:")
        print(f"   ✅ Berhasil: {successful}")
        print(f"   ❌ Gagal: {failed}")
        print(f"   📦 Total embeddings di database: {summary['total_embeddings']}")
        
        return summary
    
    def get_statistics(self):
        """Lihat statistik database"""
        if len(self.embeddings_db['embeddings']) == 0:
            print("Database kosong")
            return
        
        unique_students = np.unique(self.embeddings_db['labels'])
        
        print("\n📊 Database Statistics:")
        print(f"   Total embeddings: {len(self.embeddings_db['embeddings'])}")
        print(f"   Total siswa: {len(unique_students)}")
        print(f"\n   Detail per siswa:")
        
        for student in unique_students:
            count = np.sum(self.embeddings_db['labels'] == student)
            print(f"   - {student}: {count} foto")
    
    def remove_student(self, student_id):
        """
        Hapus siswa dari database
        
        Args:
            student_id: ID siswa yang akan dihapus
        """
        if student_id not in self.embeddings_db['labels']:
            print(f"❌ Siswa {student_id} tidak ditemukan")
            return False
        
        mask = self.embeddings_db['labels'] != student_id
        
        self.embeddings_db['embeddings'] = self.embeddings_db['embeddings'][mask]
        self.embeddings_db['labels'] = self.embeddings_db['labels'][mask]
        self.embeddings_db['image_paths'] = [
            path for i, path in enumerate(self.embeddings_db['image_paths'])
            if mask[i]
        ]
        
        self.save_embeddings()
        print(f"✅ Siswa {student_id} berhasil dihapus")
        return True

manager = StudentManager()

manager.get_statistics()

print("\n" + "="*50)
print("MENAMBAHKAN SISWA BARU")
print("="*50)

new_student_folder = input("\nMasukkan path folder foto siswa baru: ")
student_id = input("Masukkan ID siswa (misal: student_6): ")

result = manager.add_student(student_id, new_student_folder)

if result:
    print("\n✅ Siswa berhasil ditambahkan!")
    
    manager.get_statistics()