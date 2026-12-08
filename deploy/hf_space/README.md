---
title: Multimodal Shopping Assistant
emoji: 🛍️
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Ask product questions with text or a photo (CLIP + RAG)
---

# Multimodal Shopping Assistant

A chatbot that answers product questions from text and photos over ~9,900 products from the
Amazon Product Dataset 2020. Retrieval uses CLIP embeddings in ChromaDB; answers come from
gpt-oss-20b on Groq.

The catalog is about two-thirds toys, so try LEGO, Funko, Barbie, Hot Wheels or RC cars.

Built for the Generative AI: Principles and Applications final project (Group 4).
