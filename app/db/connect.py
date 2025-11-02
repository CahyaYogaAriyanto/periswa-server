import os
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

class SupabaseClient:
    def __init__(self):
        url = "https://cidfgvmspvcklrnidnxk.supabase.co"
        key = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImNpZGZndm1zcHZja2xybmlkbnhrIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NDg3MTcxNzgsImV4cCI6MjA2NDI5MzE3OH0.Ce4pejkWZx2RBLmUSPjHu9FgWMX0fRR7pEOdB5YcWrY"
        
        if not url or not key:
            raise ValueError("SUPABASE_URL dan SUPABASE_SERVICE_KEY harus diset")
        
        self.client: Client = create_client(url, key)
    
    def get_client(self):
        return self.client
    




