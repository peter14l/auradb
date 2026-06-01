# AuraDB: The Embedded Vector Search Engine

![AuraDB](https://img.shields.io/badge/Status-Beta-orange) ![Rust](https://img.shields.io/badge/Language-Rust-black)

AuraDB is a zero-configuration, deeply embedded Vector Database designed to be the "SQLite of AI Memory." It allows developers to store and search millions of high-dimensional embeddings directly within their application, with zero cloud hosting costs.

## Why AuraDB?

Currently, adding memory to an AI application requires spinning up expensive, heavy cloud databases (like Pinecone, Weaviate, or Milvus). 

AuraDB runs directly on your machine.
- **Zero Cloud Costs:** Writes vectors locally to binary files on your disk.
- **Bare-Metal Speed:** Written entirely in memory-safe Rust.
- **O(log N) Search:** Implements Hierarchical Navigable Small World (HNSW) graphs to search billions of vectors in milliseconds, bypassing O(N) brute-force scans.
- **Zero Dependencies:** Compiles into a single binary. No Docker, no Kubernetes.

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
auradb = { git = "https://github.com/peter14l/auradb.git" }
```

## Quick Start

```rust
use auradb::AuraDB;

fn main() {
    // Initialize a new DB for 1536-dimensional OpenAI embeddings
    let db = AuraDB::new(1536);

    // Insert vectors (Automatically builds the HNSW Graph in the background)
    db.insert("doc_1", vec![0.1, 0.5, ...], Some("Text content")).unwrap();

    // Fast O(log N) Search
    let results = db.search(&query_vector, 5).unwrap();

    // Persist the entire graph to disk
    db.save_to_disk("memory.auradb").unwrap();
}
```

## Architecture
1. **The Math:** Highly optimized Cosine Similarity engine.
2. **The Graph:** Multi-layered HNSW priority queues using greedy Best-First Search.
3. **The Persistence:** Uses `bincode` for extreme high-speed binary serialization, preventing JSON parsing bottlenecks.

## License
MIT License
