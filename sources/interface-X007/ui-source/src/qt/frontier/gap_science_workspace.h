#pragma once

#include <QDateTime>
#include <QJsonObject>
#include <QString>
#include <QVector>
#include <QWidget>

class QComboBox;
class QDateTimeEdit;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;
class QTableWidget;

// An intentionally offline-only science record.  It is separate from miner
// telemetry: a record is admitted only after strict validation of the durable
// GapMiner Horizon history schema.  No chain or proof status is inferred.
struct GapScienceRecord {
    QString id;
    QDateTime discoveredUtc;
    QString leftEndpoint;
    QString rightEndpoint;
    qint64 gap{0};
    double merit{0.0};
    int shift{0};
    QString proofStatus;
    QString epistemicStatus;
    QString certificateKind;
    qint64 height{-1};
    QString blockHash;
    QString device;
    QString runId;
    QString recoveryNote;
};

struct GapScienceLoadReport {
    int lines{0};
    int accepted{0};
    int duplicates{0};
    int rejected{0};
    QStringList errors;
};

struct GapScienceFilter {
    double minimumMerit{0.0};
    int shift{-1};
    QString proofStatus; // empty means all statuses
    QDateTime fromUtc;
    QDateTime toUtc;
};

// Parsing and export are kept public and deterministic so they can be tested
// without UI, RPC, a wallet, or a running miner.
bool ParseExactGapV1(const QByteArray& line, GapScienceRecord* out, QString* error);
QVector<GapScienceRecord> FilterGapScienceRecords(
    const QVector<GapScienceRecord>& records, const GapScienceFilter& filter);
bool ExportGapScienceSelectionCreateOnly(const QString& path,
                                         const QVector<GapScienceRecord>& records,
                                         bool jsonLines,
                                         QString* error);

class GapScienceWorkspace final : public QWidget {
public:
    explicit GapScienceWorkspace(QWidget* parent = nullptr);

    GapScienceLoadReport loadJournalReadOnly(const QString& journalPath);
    // Admit one line only after its append has been flushed and the writer has
    // been closed.  This keeps the science catalogue live without rescanning
    // an ever-growing journal on every discovered gap.
    bool admitDurableJournalLine(const QByteArray& line, QString* error = nullptr);
    const QVector<GapScienceRecord>& records() const { return m_records; }
    QVector<GapScienceRecord> visibleRecords() const;

private:
    void buildUi();
    void rebuildShiftChoices();
    void rebuildTable();
    GapScienceFilter activeFilter() const;
    void updateSummary(const QVector<GapScienceRecord>& visible);
    void showSelectedDetail();
    void exportSelection(bool jsonLines);

    QVector<GapScienceRecord> m_records;
    QLineEdit* m_merit = nullptr;
    QComboBox* m_shift = nullptr;
    QComboBox* m_status = nullptr;
    QDateTimeEdit* m_from = nullptr;
    QDateTimeEdit* m_to = nullptr;
    QTableWidget* m_table = nullptr;
    QPlainTextEdit* m_detail = nullptr;
    QLabel* m_summary = nullptr;
    QLabel* m_visibleCount = nullptr;
    QLabel* m_bestMerit = nullptr;
    QLabel* m_validationCount = nullptr;
    QPushButton* m_exportCsv = nullptr;
    QPushButton* m_exportJson = nullptr;
};
