#pragma once

#include "gap_science_workspace.h"

#include <QString>
#include <QByteArray>
#include <QHash>
#include <QSet>
#include <QStringList>
#include <QVector>
#include <QWidget>

class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;
class QTableWidget;

struct HorizonExportReceipt {
    QString receiptId;
    QString createdUtc;
    QString historyId;
    QString discoverer;
    QString artifactPath;
    QString artifactSha256;
    QString sourceJournalSha256;
    QString operation;
    qint64 artifactBytes{0};
    int recordCount{0};
    QString status;
};

struct HorizonPublicationReceipt {
    QString receiptId;
    QString createdUtc;
    QString historyId;
    QString status;
    QString evidence;
    QString sourceSha256;
};

QString HorizonDiscovererName(const QString& userName, QString* error = nullptr);
QString HorizonPublicationDisplayStatus(const QString& status);
QString HorizonPublicationActionGuidance(const QString& status,
                                         bool snapshotAvailable);

class ArchiveExportWorkspace final : public QWidget {
public:
    explicit ArchiveExportWorkspace(QWidget* parent = nullptr);

    void setJournalPath(const QString& path);
    void setReceiptDirectory(const QString& path);
    void setPrimeGapListSnapshotPath(const QString& path);
    void setDiscovererInput(const QString& userName);
    bool admitDurableJournalLine(const QByteArray& line, QString* error = nullptr);
    bool recordPublicationStatus(const QString& historyId,
                                 const QString& status,
                                 const QString& evidence,
                                 QString* error = nullptr);
    bool verifyPublicationNow(const QStringList& historyIds,
                              QString* error = nullptr);
    QString discovererName() const;
    QString publicationStatus(const QString& historyId) const;
    int exactRecordCount() const { return m_records.size(); }
    int pendingPublicationCount() const;
    bool exportSelectedCreateOnly(const QString& path, QString* error = nullptr);
    int automaticBackupCount() const;
    int receiptIntegrityFailureCount() const;

private:
    void loadJournal();
    void loadReceipts();
    void loadPublicationReceipts();
    void backfillAutomaticRecordBackups();
    bool persistAutomaticRecord(const QByteArray& line,
                                const GapScienceRecord& record,
                                QString* error);
    bool persistAutomaticRecord(const QByteArray& line,
                                const GapScienceRecord& record,
                                const QString& sourceJournalSha256,
                                QString* error);
    void rebuildRecordChoices();
    void rebuildCatalogue();
    void showCatalogueSelection();
    QStringList selectedPublicationHistoryIds() const;
    QStringList pendingPublicationHistoryIds() const;
    void refreshPublicationControls();
    int selectedRecordIndex() const;
    bool generateSelectedBundle(QString* error = nullptr);
    bool buildSelectedBundle(QByteArray& bytes, QString& historyId,
                             QString& discoverer, QString* error) const;
    void invalidateGeneratedBundle();
    void refresh();
    void chooseExportPath();
    bool persistReceipt(const HorizonExportReceipt& receipt, QString* error);
    bool persistPublicationReceipt(const HorizonPublicationReceipt& receipt,
                                   QString* error);

    QString m_journalPath;
    QString m_receiptDirectory;
    QString m_primeGapListSnapshotPath;
    QString m_discovererInput;
    QVector<GapScienceRecord> m_records;
    QVector<int> m_visibleIndexes;
    QVector<HorizonExportReceipt> m_receipts;
    QSet<QString> m_automaticBackupReceiptPaths;
    QVector<HorizonPublicationReceipt> m_publicationReceipts;
    QHash<QString, HorizonPublicationReceipt> m_latestPublication;
    QComboBox* m_record{};
    QLineEdit* m_search{};
    QDoubleSpinBox* m_minimumMerit{};
    QComboBox* m_proofFilter{};
    QTableWidget* m_table{};
    QPlainTextEdit* m_detail{};
    QLabel* m_custody{};
    QLabel* m_identity{};
    QLabel* m_lastSeal{};
    QLabel* m_selectedSummary{};
    QLabel* m_publicationGuidance{};
    QPlainTextEdit* m_activity{};
    QPlainTextEdit* m_bundlePreview{};
    QPushButton* m_generate{};
    QPushButton* m_copy{};
    QPushButton* m_export{};
    QPushButton* m_verifySelected{};
    QPushButton* m_verifyPending{};
    QByteArray m_generatedBundle;
    QString m_generatedHistoryId;
};
