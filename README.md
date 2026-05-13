# ACC-RAG

ACC-RAG is a simple Streamlit-based RAG app for asking questions over uploaded documents. It is inspired by the ACC-RAG paper, which proposes adaptive context compression to keep only the most useful information for answering a query efficiently.[1]

## Features

- Upload and index documents.
- Select the active document.
- Ask questions in chat format.
- View a logic trace for answer reasoning.
- Manage documents from the sidebar.

## Screenshots

### Chat view

![ChatView](screenshots/chat1.png)
![ChatView](screenshots/chat2.png)

### Sidebar and document manager

![Sidebar](screenshots/sidebar.png)



## Source Paper

This project is based on **“Enhancing RAG Efficiency with Adaptive Context Compression”** by Shuyu Guo, Shuo Zhang, and Zhaochun Ren. The paper introduces Adaptive Context Compression for RAG (ACC-RAG), a framework that dynamically adjusts compression rates based on query complexity and reports more than 4 times faster inference than standard RAG while maintaining or improving accuracy.

Paper link: [ACC-RAG](https://arxiv.org/abs/2507.22931)

## Run

```bash
git clone https://github.com/pranjalparmar/Adaptive-Contextual-Compression-RAG.git
cd Adaptive-Contextual-Compression-RAG
pip install -r requirements.txt
streamlit run main.py
```