#pragma once

#include <QByteArray>
#include <QDateTime>
#include <QString>
#include <QStringList>
#include <QVector>

#include <atomic>
#include <functional>

struct DirectBlockHeaderRecord {
    quint64 streamOrdinal{0};
    QString network;
    QString fileName;
    quint64 frameOffset{0};
    quint32 blockBytes{0};
    QString blockHash;
    QString previousHash;
    QDateTime blockUtc;
    quint64 difficultyQ48{0};
    quint32 nonce{0};
    quint16 shift{0};
    quint32 adderBytes{0};
    // The serialized adder is retained exactly as it appears in the block
    // header (little-endian, lower-case hex).  It is sufficient, together
    // with blockHash and shift, to reconstruct the PoW start prime locally.
    QString adderHex;
};

struct DirectBlockGapCoordinates {
    bool available{false};
    QString startPrime;
    QString nextPrime;
    quint64 gapSize{0};
    QString error;
};

struct DirectBlockScanReport {
    QString blocksDirectory;
    quint64 filesVisited{0};
    quint64 framesParsed{0};
    quint64 bytesMapped{0};
    quint64 corruptFrames{0};
    quint64 incompleteTails{0};
    bool cancelled{false};
    qint64 elapsedMilliseconds{0};
    QVector<DirectBlockHeaderRecord> retained;
    QStringList errors;
};

using DirectBlockProgress = std::function<void(quint64 frames, quint64 bytes)>;

// Reads blk*.dat directly and read-only. Transactions are skipped using the
// frame size; only the legacy Gapcoin header is decoded. The retained window
// is bounded so a complete chain scan cannot monopolise UI memory.
DirectBlockScanReport ScanGapcoinBlockFilesReadOnly(
    const QString& blocksDirectory,
    qsizetype maximumRetained = 4096,
    std::atomic_bool* cancel = nullptr,
    DirectBlockProgress progress = {});

// Reconstructs the exact PoW endpoints encoded by a legacy Gapcoin header.
// This is local-only and fail-closed: malformed/non-256-bit hashes, invalid
// shifts/adders, composite starts, and bounded-search exhaustion are errors,
// never approximate coordinates.
DirectBlockGapCoordinates DecodeDirectBlockGap(const DirectBlockHeaderRecord& record);

bool DirectBlockGapMatches(const DirectBlockHeaderRecord& record,
                           const QString& startPrime,
                           qint64 gapSize,
                           DirectBlockGapCoordinates* coordinates = nullptr);
