import os
import numpy as np
import pickle
from deepface import DeepFace
from tqdm import tqdm
import cv2

def extract_all_embeddings(data_dir, output_file, model_name="Facenet512"):
    """
    Extract embeddings dari semua foto siswa
    
    Args:
        data_dir: Path ke folder data (yang berisi folder per siswa)
        output_file: File untuk menyimpan embeddings
        model_name: Model yang digunakan
    """
    
    embeddings_db = {
        'embeddings': [],
        'labels': [],
        'image_paths': []
    }
    
    student_folders = [f for f in os.listdir(data_dir) 
                      if os.path.isdir(os.path.join(data_dir, f))]
    
    print(f"Ditemukan {len(student_folders)} siswa")
    
    for student_id in student_folders:
        student_path = os.path.join(data_dir, student_id)
        image_files = [f for f in os.listdir(student_path) 
                      if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"\nProcessing {student_id}: {len(image_files)} foto")
        
        successful = 0
        failed = 0
        
        for img_file in tqdm(image_files):
            img_path = os.path.join(student_path, img_file)
            
            try:
                embedding_objs = DeepFace.represent(
                    img_path=img_path,
                    model_name=model_name,
                    enforce_detection=True,
                    detector_backend='retinaface'
                )
                
                if embedding_objs:
                    embedding = np.array(embedding_objs[0]["embedding"])
                    
                    embeddings_db['embeddings'].append(embedding)
                    embeddings_db['labels'].append(student_id)
                    embeddings_db['image_paths'].append(img_path)
                    
                    successful += 1
                    
            except Exception as e:
                print(f"  ❌ Error pada {img_file}: {str(e)}")
                failed += 1
        
        print(f"  ✅ Berhasil: {successful}, ❌ Gagal: {failed}")
    
    embeddings_db['embeddings'] = np.array(embeddings_db['embeddings'])
    embeddings_db['labels'] = np.array(embeddings_db['labels'])
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'wb') as f:
        pickle.dump(embeddings_db, f)
    
    print(f"\n✅ Embeddings disimpan ke {output_file}")
    print(f"Total embeddings: {len(embeddings_db['embeddings'])}")
    
    return embeddings_db

data_directory = "data"
output_path = "embeddings/face_embeddings.pkl"

print("🚀 Mulai extract embeddings...")
embeddings = extract_all_embeddings(data_directory, output_path)
print("✅ Selesai!")