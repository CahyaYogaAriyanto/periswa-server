import numpy as np
from deepface import DeepFace
import os
import json
import tempfile
from typing import Dict, Any, List, Tuple, Optional

from app.services.face_service import FaceService

class RecognitionService:
    def __init__(self, supabase_client, face_service: FaceService, model_name: str = "Facenet512"):
        self.supabase_client = supabase_client
        self.model_name = model_name
        self.face_service = face_service
        self.embeddings_db = None
        self.load_database_from_supabase()

    def load_database_from_supabase(self) -> bool:
        """Load/reload embeddings database from Supabase"""
        try:
            print("📂 Loading embeddings database from Supabase...")
            response = self.supabase_client.table("face_embeddings").select("*").execute()

            if response.data:
                embeddings_list = []
                student_ids_list = []
                storage_paths_list = []

                for row in response.data:
                    try:
                        embedding_data = row.get("embedding")
                        embedding_array = None

                        # Supabase client typically deserializes JSONB to Python list directly
                        if isinstance(embedding_data, list):
                            embedding_array = np.array(embedding_data, dtype=np.float32)
                        elif isinstance(embedding_data, str): # Fallback if it's a JSON string
                            embedding_array = np.array(json.loads(embedding_data), dtype=np.float32)
                        else:
                            print(f"  ❌ Unexpected embedding format for student_id {row.get('student_id')}: {type(embedding_data)}. Skipping.")
                            continue

                        if embedding_array is not None:
                            embeddings_list.append(embedding_array)
                            student_ids_list.append(row.get("student_id"))
                            storage_paths_list.append(row.get("storage_path"))
                        else:
                            print(f"  ❌ Null or invalid embedding for student_id {row.get('student_id')}. Skipping.")

                    except Exception as e:
                         print(f"  ❌ Error processing embedding for student_id {row.get('student_id')}: {e}")

                if embeddings_list:
                    self.embeddings_db = {
                        'embeddings': np.array(embeddings_list),
                        'student_ids': np.array(student_ids_list),
                        'storage_paths': np.array(storage_paths_list)
                    }
                    print(f"✅ Loaded {len(self.embeddings_db['embeddings'])} embeddings from Supabase")
                    unique_students = np.unique(self.embeddings_db['student_ids'])
                    print(f"   Student IDs in database: {list(unique_students)}")
                    return True
                else:
                    print("❌ No valid embeddings found after processing.")
                    self.embeddings_db = None
                    return False
            else:
                print("❌ No embeddings found in the 'face_embeddings' table or table does not exist.")
                self.embeddings_db = None
                return False

        except Exception as e:
            print(f"❌ Error loading database from Supabase: {e}")
            self.embeddings_db = None
            return False

    def recognize_from_bytes(self, image_bytes: bytes, threshold: float = 0.6) -> Dict[str, Any]:
        """
        Recognize face from image bytes.
        """
        if self.embeddings_db is None or len(self.embeddings_db['embeddings']) == 0:
            return {"success": False, "message": "Embedding database not loaded or empty"}

        try:
            query_embedding = self.face_service.extract_embedding_from_bytes(image_bytes)

            if query_embedding is None:
                return {
                    "success": False,
                    "message": "No face detected in test image"
                }

            similarities = []
            for idx, db_embedding in enumerate(self.embeddings_db['embeddings']):
                similarity = self.face_service.compare_embeddings(query_embedding, db_embedding)
                similarities.append({
                    'student_id': self.embeddings_db['student_ids'][idx],
                    'similarity': float(similarity),
                    'storage_path': self.embeddings_db['storage_paths'][idx]
                })

            similarities.sort(key=lambda x: x['similarity'], reverse=True)

            best_match = similarities[0] if similarities else None

            if best_match and best_match['similarity'] >= threshold:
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
                    "best_similarity": best_match['similarity'] if best_match else 0,
                    "top_matches": similarities[:3] if similarities else []
                }

        except Exception as e:
            return {
                "success": False,
                "message": f"Error during recognition: {str(e)}"
            }

    def reload_embeddings_database(self):
        """Manually trigger a reload of the embeddings database."""
        self.load_database_from_supabase()