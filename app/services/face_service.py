import numpy as np
import pickle
from deepface import DeepFace
import io
from PIL import Image
import tempfile
import os

class FaceService:
    def __init__(self, model_name="Facenet512"):
        self.model_name = model_name
    
    def extract_embedding_from_bytes(self, image_bytes: bytes):
        """
        Extract embedding dari image bytes (downloaded dari Supabase)
        
        Returns:
            numpy array: embedding vector
        """
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                tmp_file.write(image_bytes)
                tmp_path = tmp_file.name
            
            embedding_objs = DeepFace.represent(
                img_path=tmp_path,
                model_name=self.model_name,
                enforce_detection=True,
                detector_backend='retinaface'
            )
            
            os.unlink(tmp_path)
            
            if embedding_objs:
                embedding = np.array(embedding_objs[0]["embedding"])
                print(f"✅ Extracted embedding of shape {embedding.shape}")
                return embedding
            
            return None
            
        except Exception as e:
            print(f"Error extracting embedding: {str(e)}")
            if 'tmp_path' in locals() and os.path.exists(tmp_path):
                os.unlink(tmp_path)
            return None
    
    def compare_embeddings(self, embedding1: np.ndarray, embedding2: np.ndarray):
        """Cosine similarity"""
        similarity = np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )
        return float(similarity)
    
    def find_best_match(self, query_embedding: np.ndarray, database_embeddings: list, threshold=0.6):
        """
        Find best match from database
        
        Args:
            query_embedding: embedding to match
            database_embeddings: list of (student_id, embedding)
            threshold: minimum similarity
        
        Returns:
            (student_id, similarity) or None
        """
        best_match_id = None
        best_similarity = 0.0
        
        for student_id, db_embedding in database_embeddings:
            similarity = self.compare_embeddings(query_embedding, db_embedding)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match_id = student_id
        
        if best_similarity >= threshold:
            return (best_match_id, best_similarity)
        
        return None