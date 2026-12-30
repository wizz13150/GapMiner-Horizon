#pragma once

#include "direct_block_index.h"
#include "prime_gap_list_catalog.h"

#include <QWidget>

#include <atomic>

class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;
class QTableWidget;
class QThread;
class QTabWidget;
class QDoubleSpinBox;
class QNetworkAccessManager;
class QNetworkReply;

class BlockchainScienceWorkspace final : public QWidget {
public:
    explicit BlockchainScienceWorkspace(QWidget* parent = nullptr);
    ~BlockchainScienceWorkspace() override;

    void setBlocksDirectory(const QString& path);
    QString blocksDirectory() const;
    const DirectBlockScanReport& lastReport() const { return m_report; }

private:
    void startScan();
    void cancelScan();
    void applyReport(DirectBlockScanReport report);
    void showSelectedHeader();
    void loadPrimeGapList();
    void syncPrimeGapList(bool force);
    void finishPrimeGapListSync();
    void refreshGlobalCatalog();
    void showSelectedGlobalGap();
    void refreshCorrelationLens();
    void searchCorrelation();

    QLineEdit* m_path{};
    QPushButton* m_scan{};
    QPushButton* m_cancelButton{};
    QLabel* m_sourceMetric{};
    QLabel* m_chainMetric{};
    QLabel* m_latencyMetric{};
    QLabel* m_state{};
    QTableWidget* m_table{};
    QPlainTextEdit* m_detail{};
    QTabWidget* m_lenses{};
    QLineEdit* m_pglPath{};
    QPushButton* m_pglSync{};
    QTableWidget* m_globalTable{};
    QPlainTextEdit* m_globalDetail{};
    QLabel* m_globalState{};
    QLabel* m_correlationState{};
    QLineEdit* m_correlationIdentity{};
    QLineEdit* m_correlationStartPrime{};
    QLineEdit* m_correlationGap{};
    QPushButton* m_correlationSearch{};
    QTableWidget* m_correlationTable{};
    QPlainTextEdit* m_correlationDetail{};
    QDoubleSpinBox* m_customMerit{};
    PrimeGapListMeritBand m_meritBand{PrimeGapListMeritBand::All};
    PrimeGapListCatalog m_globalCatalog;
    QNetworkAccessManager* m_pglNetwork{};
    QNetworkReply* m_pglReply{};
    QString m_pglCachePath;
    QThread* m_worker{};
    std::atomic_bool m_cancel{false};
    DirectBlockScanReport m_report;
};
