# Generative AI Application using FastAPI & OpenRouter

## 📌 Problem Statement
Develop a generative AI application using an AI API to perform:
- Text Generation
- Text Summarization
- Chatbot functionality  
Evaluate API response quality and usability.

---

## 🚀 Project Overview
This project is a web-based Generative AI application built using:

- FastAPI (Backend)
- OpenRouter API (LLM access)
- Mistral-7B-Instruct Model
- HTML/CSS/JavaScript (Frontend)
- Render (Deployment)

The system allows users to:
- Generate structured text
- Summarize input content
- Interact with a conversational chatbot
- Evaluate summaries using ROUGE metrics

---

## 🧠 Features Implemented
- Text Generation Endpoint
- Summarization Endpoint
- Chat with session memory
- ROUGE evaluation for quality assessment
- Retry mechanism for API reliability
- Usage logging
- Cloud deployment on Render

---

## 🏗️ Architecture

User → FastAPI (Render) → OpenRouter API → LLM Model → Response

---

## 📊 Evaluation
The summarization feature is evaluated using:
- ROUGE-1
- ROUGE-L

This measures overlap between generated and reference summaries.

---

## ⚙️ Tech Stack
- Python
- FastAPI
- Uvicorn
- Requests
- Rouge-Score
- OpenRouter API
- Render (Cloud Deployment)

---

## 🌐 Live Deployment
Deployed on Render (Free Tier).

---

## 📌 Conclusion
This project demonstrates practical implementation of generative AI using API-based large language models.  
It showcases text generation, summarization, chatbot memory handling, response evaluation, and cloud deployment in a production-like environment.
