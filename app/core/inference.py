import numpy as np
import pickle
from deepface import DeepFace
import sys
import os

class FaceRecognizer:
    def __init__(self, embeddings_file="embeddings/face_embeddings.pkl"):
        self.embeddings_file = embeddings_file
        self.embeddings_db = None
        self.load_database()
    
    def load_database(self):
        """Load/reload embeddings database"""
        if not os.path.exists(self.embeddings_file):
            print(f"❌ Database tidak ditemukan: {self.embeddings_file}")
            return False
        
        with open(self.embeddings_file, 'rb') as f:
            self.embeddings_db = pickle.load(f)
        
        print(f"✅ Database loaded: {len(self.embeddings_db['embeddings'])} embeddings")
        unique_students = np.unique(self.embeddings_db['labels'])
        print(f"   Siswa terdaftar: {list(unique_students)}")
        return True
    
    def recognize(self, test_image_path, threshold=0.6, model_name="Facenet512"):
        """
        Recognize wajah dari test image
        
        Returns:
            dict: hasil recognition
        """
        
        if self.embeddings_db is None:
            return {"success": False, "message": "Database not loaded"}
        
        try:
            test_embedding_objs = DeepFace.represent(
                img_path=test_image_path,
                model_name=model_name,
                enforce_detection=True,
                detector_backend='retinaface'
            )
            
            if not test_embedding_objs:
                return {
                    "success": False,
                    "message": "No face detected"
                }
            
            test_embedding = np.array(test_embedding_objs[0]["embedding"])
            
            similarities = []
            
            for idx, db_embedding in enumerate(self.embeddings_db['embeddings']):
                similarity = np.dot(test_embedding, db_embedding) / (
                    np.linalg.norm(test_embedding) * np.linalg.norm(db_embedding)
                )
                similarities.append({
                    'student_id': self.embeddings_db['labels'][idx],
                    'similarity': similarity,
                    'image_path': self.embeddings_db['image_paths'][idx]
                })
            
            similarities.sort(key=lambda x: x['similarity'], reverse=True)
            
            best_match = similarities[0]
            
            if best_match['similarity'] >= threshold:
                return {
                    "success": True,
                    "student_id": best_match['student_id'],
                    "confidence": best_match['similarity'],
                    "top_matches": similarities[:3]  
                }
            else:
                return {
                    "success": False,
                    "message": "No match found",
                    "best_similarity": best_match['similarity'],
                    "top_matches": similarities[:3]
                }
                
        except Exception as e:
            return {
                "success": False,
                "message": f"Error: {str(e)}"
            }
    
    def recognize_multiple(self, test_images, threshold=0.6):
        """Test recognition untuk multiple images"""
        results = []
        
        for img_path in test_images:
            print(f"\n🔍 Testing: {img_path}")
            result = self.recognize(img_path, threshold)
            results.append(result)
            
            if result['success']:
                print(f"   ✅ {result['student_id']} ({result['confidence']*100:.2f}%)")
            else:
                print(f"   ❌ {result['message']}")
        
        return results


recognizer = FaceRecognizer()

if len(sys.argv) < 2:
    print("\nUsage:")
    print("  python test_recognition_v2.py <image_path>")
    print("  python test_recognition_v2.py <image1> <image2> <image3> ...")
    sys.exit(1)

test_images = sys.argv[1:]

print("\n" + "="*60)
print("FACE RECOGNITION TEST")
print("="*60)

for img_path in test_images:
    if not os.path.exists(img_path):
        print(f"\n❌ File tidak ditemukan: {img_path}")
        continue
    
    print(f"\n📸 Testing: {img_path}")
    print("-" * 60)
    
    result = recognizer.recognize(img_path, threshold=0.6)
    
    if result['success']:
        print(f"\n✅ RECOGNIZED!")
        print(f"   Student ID  : {result['student_id']}")
        print(f"   Confidence  : {result['confidence']*100:.2f}%")
        
        print(f"\n   Top 3 Matches:")
        for i, match in enumerate(result['top_matches'], 1):
            print(f"   {i}. {match['student_id']}: {match['similarity']*100:.2f}%")
    else:
        print(f"\n❌ NOT RECOGNIZED")
        print(f"   Message: {result['message']}")
        
        if 'best_similarity' in result:
            print(f"   Best similarity: {result['best_similarity']*100:.2f}%")
        
        if 'top_matches' in result:
            print(f"\n   Top 3 Matches:")
            for i, match in enumerate(result['top_matches'], 1):
                print(f"   {i}. {match['student_id']}: {match['similarity']*100:.2f}%")