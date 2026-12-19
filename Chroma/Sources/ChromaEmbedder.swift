// Copyright 2025 Chroma
// Licensed under the Apache License, Version 2.0
// Integration with MLXEmbedders for text embedding generation

import Foundation
import Hub
import MLX
import MLXEmbedders
import MLXLMCommon

/// ChromaEmbedder provides a simplified interface for generating text embeddings
/// compatible with Chroma vector database operations.
public class ChromaEmbedder {
    
    /// Available embedding models from MLXEmbedders
    public enum EmbeddingModel: String, CaseIterable {
        case bgeMicro = "TaylorAI/bge-micro-v2"
        case gteTiny = "TaylorAI/gte-tiny"
        case miniLML6 = "sentence-transformers/all-MiniLM-L6-v2"
        case miniLML12 = "sentence-transformers/all-MiniLM-L12-v2"
        case bgeSmall = "BAAI/bge-small-en-v1.5"
        case bgeBase = "BAAI/bge-base-en-v1.5"
        case bgeLarge = "BAAI/bge-large-en-v1.5"
        case mixedbreadLarge = "mixedbread-ai/mxbai-embed-large-v1"
        
        /// Display name for the model
        public var displayName: String {
            switch self {
            case .bgeMicro: return "BGE Micro v2"
            case .gteTiny: return "GTE Tiny"
            case .miniLML6: return "MiniLM L6 v2"
            case .miniLML12: return "MiniLM L12 v2"
            case .bgeSmall: return "BGE Small EN v1.5"
            case .bgeBase: return "BGE Base EN v1.5"
            case .bgeLarge: return "BGE Large EN v1.5"
            case .mixedbreadLarge: return "Mixedbread Large v1"
            }
        }
        
        /// Embedding dimensions for each model
        public var embeddingDimensions: Int {
            switch self {
            case .bgeMicro: return 384
            case .gteTiny: return 384
            case .miniLML6: return 384
            case .miniLML12: return 384
            case .bgeSmall: return 384
            case .bgeBase: return 768
            case .bgeLarge: return 1024
            case .mixedbreadLarge: return 1024
            }
        }
    }
    
    public let model: EmbeddingModel
    public let embeddingDimensions: Int
    
    private var modelContainer: EmbedderModelContainer?
    var isInitialized: Bool { modelContainer != nil }
    private let hubApi = HubApi()

    /// Initialize ChromaEmbedder with a specific model
    /// - Parameter model: The embedding model to use
    public init(model: EmbeddingModel = .miniLML6) {
        self.model = model
        self.embeddingDimensions = model.embeddingDimensions
    }
    
    /// Load the embedding model (call this before generating embeddings)
    /// - Throws: ChromaEmbedderError if model loading fails
    public func loadModel() async throws {
        do {
            let directory = try await modelDirectory()
            var context = try await EmbedderModelFactory.shared.load(
                from: directory,
                using: ChromaTokenizerLoader()
            )
            if Self.needsLegacyPooling(in: directory) {
                context = EmbedderModelContext(
                    configuration: context.configuration,
                    model: context.model,
                    tokenizer: context.tokenizer,
                    pooling: Pooling(strategy: context.model.poolingStrategy ?? .none)
                )
            }
            modelContainer = EmbedderModelContainer(context: context)
        } catch {
            throw ChromaEmbedderError.modelLoadingFailed(model.displayName, error)
        }
    }
    
    // MLX 2 fell back to the model's pooler if any flag was missing. Changing
    // that choice would make new MiniLM queries incompatible with stored vectors.
    private static func needsLegacyPooling(in directory: URL) -> Bool {
        let url = directory.appending(path: "1_Pooling/config.json")
        guard let data = try? Data(contentsOf: url),
              let config = try? JSONSerialization.jsonObject(with: data, options: .json5Allowed) as? [String: Any]
        else { return false }

        let flags = ["pooling_mode_cls_token", "pooling_mode_mean_tokens",
                     "pooling_mode_max_tokens", "pooling_mode_lasttoken"]
        return flags.contains { config[$0] as? Bool == nil }
    }

    // Keep the HubApi snapshot location used by existing installations.
    private func modelDirectory() async throws -> URL {
        let repo = Hub.Repo(id: model.rawValue)
        do {
            return try await hubApi.snapshot(
                from: repo,
                matching: [
                    "*.safetensors", "config.json", "1_Pooling/config.json",
                    "tokenizer.json", "tokenizer_config.json", "chat_template.json", "chat_template.jinja"
                ]
            )
        } catch Hub.HubClientError.authorizationRequired, Hub.HubClientError.downloadError,
                Hub.HubClientError.networkError, is URLError {
            // Hub can wrap a lost connection in downloadError. Validate the cached files before use.
            try Task.checkCancellation()
            return try await HubApi(useOfflineMode: true).snapshot(from: repo)
        }
    }

    /// Generate embeddings for a single text
    /// - Parameter text: The text to embed
    /// - Returns: Embedding as an array of floats compatible with Chroma
    /// - Throws: ChromaEmbedderError if embedding generation fails
    public func embed(text: String) async throws -> [Float] {
        guard let container = modelContainer else {
            throw ChromaEmbedderError.modelNotLoaded
        }

        return await encodeText(text, container: container)
    }

    /// Generate embeddings for multiple texts using batched inference
    /// - Parameter texts: Array of texts to embed
    /// - Returns: 2D array of embeddings compatible with Chroma addDocuments/queryCollection
    /// - Throws: ChromaEmbedderError if embedding generation fails
    public func embed(texts: [String]) async throws -> [[Float]] {
        guard let container = modelContainer else {
            throw ChromaEmbedderError.modelNotLoaded
        }

        guard !texts.isEmpty else {
            return []
        }

        var allEmbeddings: [[Float]] = []

        let batchSize = 32
        for chunk in texts.chunked(into: batchSize) {
            let batchEmbeddings = await encodeBatch(chunk, container: container)
            allEmbeddings.append(contentsOf: batchEmbeddings)
        }

        return allEmbeddings
    }

    // Encode a single text using MLXEmbedders
    private func encodeText(_ text: String, container: EmbedderModelContainer) async -> [Float] {
        return await container.perform { context in
            let tokens = context.tokenizer.encode(text: text)
            let input = MLXArray(tokens).expandedDimensions(axis: 0)
            let tokenTypes = MLXArray.zeros(like: input)
            let output = context.pooling(
                context.model(input, positionIds: nil, tokenTypeIds: tokenTypes, attentionMask: nil),
                normalize: true
            )
            eval(output)
            return output.asArray(Float.self)
        }
    }

    // Encode a batch of texts with padding and attention masking
    private func encodeBatch(_ texts: [String], container: EmbedderModelContainer) async -> [[Float]] {
        return await container.perform { context in
            let tokensList = texts.map { context.tokenizer.encode(text: $0) }
            let padToken = context.tokenizer.eosTokenId ?? 0
            let maxLen = tokensList.map(\.count).max() ?? 0

            var padded = [[Int]]()
            var mask = [[Float]]()
            for tokens in tokensList {
                let paddingCount = maxLen - tokens.count
                padded.append(tokens + Array(repeating: padToken, count: paddingCount))
                mask.append(
                    Array(repeating: Float(1.0), count: tokens.count) +
                    Array(repeating: Float(0.0), count: paddingCount)
                )
            }

            let input = MLXArray(padded.flatMap { $0 }).reshaped(texts.count, maxLen)
            let attentionMask = MLXArray(mask.flatMap { $0 }).reshaped(texts.count, maxLen)

            let tokenTypes = MLXArray.zeros(like: input)
            let modelOutput = context.model(
                input, positionIds: nil, tokenTypeIds: tokenTypes, attentionMask: attentionMask
            )
            let pooled = context.pooling(modelOutput, mask: attentionMask, normalize: true)
            eval(pooled)

            // Extract individual embeddings from the batch
            var embeddings = [[Float]]()
            for i in 0..<texts.count {
                embeddings.append(pooled[i].asArray(Float.self))
            }
            return embeddings
        }
    }
}

/// Errors that can occur during embedding operations
public enum ChromaEmbedderError: Error, LocalizedError {
    case modelNotLoaded
    case modelLoadingFailed(String, Error)
    case embeddingFailed([String], Error)
    
    public var errorDescription: String? {
        switch self {
        case .modelNotLoaded:
            return "Embedding model not loaded. Call loadModel() first."
        case .modelLoadingFailed(let modelName, let error):
            return "Failed to load embedding model '\(modelName)': \(error.localizedDescription)"
        case .embeddingFailed(let texts, let error):
            return "Failed to generate embeddings for \(texts.count) text(s): \(error.localizedDescription)"
        }
    }
}

// MARK: - Array Extension for Chunking

private extension Array {
    func chunked(into size: Int) -> [[Element]] {
        return stride(from: 0, to: count, by: size).map {
            Array(self[$0..<Swift.min($0 + size, count)])
        }
    }
}
