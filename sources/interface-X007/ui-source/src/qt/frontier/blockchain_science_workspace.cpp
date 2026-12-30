#include "blockchain_science_workspace.h"
#include "horizon_workspace_style.h"

#include <QDir>
#include <QDoubleSpinBox>
#include <QBuffer>
#include <QButtonGroup>
#include <QCryptographicHash>
#include <QFile>
#include <QFileDialog>
#include <QFrame>
#include <QGridLayout>
#include <QHeaderView>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMetaObject>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QPlainTextEdit>
#include <QPointer>
#include <QPushButton>
#include <QSaveFile>
#include <QSettings>
#include <QSplitter>
#include <QStandardPaths>
#include <QTabWidget>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <utility>

namespace {
QString readableDifficulty(quint64 q48)
{
    return QString::number(static_cast<double>(q48) / 281474976710656.0, 'f', 6);
}
QString defaultBlocksDirectory()
{
    const QString appData = qEnvironmentVariable("APPDATA");
    return appData.isEmpty() ? QString{} : QDir(appData).filePath("Gapcoin/blocks");
}
constexpr auto kPrimeGapListUrl =
    "https://raw.githubusercontent.com/primegap-list-project/prime-gap-list/master/allgaps.sql";
constexpr qint64 kMaxPrimeGapListBytes = 32LL * 1024LL * 1024LL;
QString addGapToDecimal(QString number, qint64 gap)
{
    // Gap sizes fit qint64; p does not.  Decimal addition is exact and keeps
    // the correlation key independent of any third-party big-number library.
    int carry = 0;
    int pos = number.size() - 1;
    while (gap > 0 || carry > 0) {
        const int add = int(gap % 10); gap /= 10;
        if (pos < 0) { number.prepend('0'); pos = 0; }
        const int sum = (number[pos].unicode() - u'0') + add + carry;
        number[pos] = QChar(u'0' + (sum % 10)); carry = sum / 10; --pos;
    }
    return number;
}
}

BlockchainScienceWorkspace::BlockchainScienceWorkspace(QWidget* parent) : QWidget(parent)
{
    setObjectName(QStringLiteral("blockchainScienceWorkspace"));
    setAttribute(Qt::WA_StyledBackground, true);
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(26, 20, 26, 22);
    root->setSpacing(12);

    auto* hero = new QFrame(this);
    hero->setObjectName(QStringLiteral("chainHero"));
    auto* heroLayout = new QVBoxLayout(hero);
    heroLayout->setContentsMargins(20, 15, 20, 15);
    auto* eyebrow = new QLabel(QStringLiteral("CHAIN LENS · BLOCK  →  p  ──  Δ  ──  q"), hero);
    eyebrow->setObjectName(QStringLiteral("chainEyebrow"));
    auto* title = new QLabel(QStringLiteral("GAP SCIENCE"), hero);
    title->setObjectName(QStringLiteral("chainTitle"));
    auto* subtitle = new QLabel(QStringLiteral(
        "A read-only scientific explorer over Gapcoin block files. Transactions are skipped, "
        "the index is bounded, and mining never waits for the explorer."), hero);
    subtitle->setObjectName(QStringLiteral("chainSubtitle"));
    subtitle->setWordWrap(true);
    heroLayout->addWidget(eyebrow); heroLayout->addWidget(title); heroLayout->addWidget(subtitle);
    root->addWidget(hero);

    m_lenses = new QTabWidget(this);
    m_lenses->setObjectName(QStringLiteral("scienceLenses"));
    auto* chainLens = new QWidget(m_lenses);
    auto* chainRoot = new QVBoxLayout(chainLens);
    chainRoot->setContentsMargins(0, 4, 0, 0);
    chainRoot->setSpacing(12);

    auto* metrics = new QHBoxLayout;
    m_sourceMetric = new QLabel(this); m_chainMetric = new QLabel(this); m_latencyMetric = new QLabel(this);
    for (auto* metric : {m_sourceMetric, m_chainMetric, m_latencyMetric}) {
        metric->setObjectName(QStringLiteral("chainMetric"));
        metric->setAlignment(Qt::AlignCenter); metrics->addWidget(metric, 1);
    }
    chainRoot->addLayout(metrics);

    auto* source = new QFrame(this);
    source->setObjectName(QStringLiteral("chainCard"));
    auto* sourceLayout = new QVBoxLayout(source);
    auto* sourceTitle = new QLabel(QStringLiteral("DIRECT BLOCK SOURCE · NO PER-BLOCK RPC"), source);
    sourceTitle->setObjectName(QStringLiteral("chainCardTitle"));
    auto* sourceRow = new QHBoxLayout;
    m_path = new QLineEdit(defaultBlocksDirectory(), source);
    auto* browse = new QPushButton(QStringLiteral("BROWSE"), source);
    m_scan = new QPushButton(QStringLiteral("BUILD / REFRESH INDEX"), source);
    m_cancelButton = new QPushButton(QStringLiteral("CANCEL"), source);
    m_cancelButton->setEnabled(false);
    sourceRow->addWidget(m_path, 1); sourceRow->addWidget(browse); sourceRow->addWidget(m_scan);
    sourceRow->addWidget(m_cancelButton);
    m_state = new QLabel(QStringLiteral("IDLE · direct reader has not touched the blockchain"), source);
    m_state->setObjectName(QStringLiteral("chainHint"));
    sourceLayout->addWidget(sourceTitle); sourceLayout->addLayout(sourceRow); sourceLayout->addWidget(m_state);
    chainRoot->addWidget(source);

    auto* split = new QSplitter(Qt::Horizontal, this);
    split->setChildrenCollapsible(false);
    m_table = new QTableWidget(split);
    m_table->setColumnCount(7);
    m_table->setHorizontalHeaderLabels({"Stream", "UTC", "Shift", "Network difficulty", "Block hash", "File", "Bytes"});
    m_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_table->setSelectionBehavior(QAbstractItemView::SelectRows);
    m_table->setSelectionMode(QAbstractItemView::SingleSelection);
    m_table->verticalHeader()->hide();
    m_table->horizontalHeader()->setStretchLastSection(false);
    m_table->horizontalHeader()->setSectionResizeMode(4, QHeaderView::Stretch);
    m_detail = new QPlainTextEdit(split);
    m_detail->setReadOnly(true);
    m_detail->setPlaceholderText(QStringLiteral("Select an indexed block header to inspect its immutable coordinates."));
    split->setStretchFactor(0, 3); split->setStretchFactor(1, 2);
    chainRoot->addWidget(split, 1);

    auto* globalLens = new QWidget(m_lenses);
    auto* globalRoot = new QVBoxLayout(globalLens);
    globalRoot->setContentsMargins(0, 8, 0, 0); globalRoot->setSpacing(10);
    auto* globalIntro = new QLabel(QStringLiteral(
        "GLOBAL GAPCOIN LENS · OFFICIAL PRIME GAP LIST · CACHED / REPRODUCIBLE"), globalLens);
    globalIntro->setObjectName(QStringLiteral("chainCardTitle")); globalRoot->addWidget(globalIntro);
    auto* importRow = new QHBoxLayout;
    m_pglCachePath = QDir(QStandardPaths::writableLocation(
        QStandardPaths::AppLocalDataLocation)).filePath(
            QStringLiteral("science/prime-gap-list/allgaps.sql"));
    m_pglPath = new QLineEdit(globalLens);
    m_pglPath->setText(QFileInfo::exists(m_pglCachePath) ? m_pglCachePath : QString{});
    m_pglPath->setPlaceholderText(QStringLiteral("Official cache or a local allgaps.sql snapshot"));
    auto* pglBrowse = new QPushButton(QStringLiteral("BROWSE allgaps.sql"), globalLens);
    auto* pglLoad = new QPushButton(QStringLiteral("LOAD LOCAL CATALOGUE"), globalLens);
    m_pglSync = new QPushButton(QStringLiteral("SYNC OFFICIAL"), globalLens);
    m_pglSync->setToolTip(QStringLiteral(
        "Refresh the official Prime Gap List snapshot. The previous validated cache remains usable on failure."));
    importRow->addWidget(m_pglPath, 1); importRow->addWidget(pglBrowse);
    importRow->addWidget(pglLoad); importRow->addWidget(m_pglSync); globalRoot->addLayout(importRow);
    auto* bands = new QHBoxLayout;
    const auto addBand = [this, bands, globalLens](const QString& label, PrimeGapListMeritBand band) {
        auto* button = new QPushButton(label, globalLens); bands->addWidget(button);
        connect(button, &QPushButton::clicked, this, [this, band] { m_meritBand = band; refreshGlobalCatalog(); });
    };
    addBand("ALL", PrimeGapListMeritBand::All); addBand("M25+", PrimeGapListMeritBand::M25); addBand("M30+", PrimeGapListMeritBand::M30);
    addBand("M35+", PrimeGapListMeritBand::M35); addBand("M40+", PrimeGapListMeritBand::M40); addBand("M41.939+", PrimeGapListMeritBand::M41939);
    auto* custom = new QLabel(QStringLiteral("CUSTOM ≥"), globalLens); m_customMerit = new QDoubleSpinBox(globalLens);
    m_customMerit->setRange(0.0, 1000.0); m_customMerit->setDecimals(6); m_customMerit->setSingleStep(0.25);
    auto* customButton = new QPushButton(QStringLiteral("APPLY"), globalLens); bands->addWidget(custom); bands->addWidget(m_customMerit); bands->addWidget(customButton); bands->addStretch(); globalRoot->addLayout(bands);
    m_globalState = new QLabel(QStringLiteral("OFFICIAL CATALOGUE · INITIALIZING CACHE"), globalLens); m_globalState->setObjectName(QStringLiteral("chainHint")); globalRoot->addWidget(m_globalState);
    auto* globalSplit = new QSplitter(Qt::Horizontal, globalLens); globalSplit->setChildrenCollapsible(false);
    m_globalTable = new QTableWidget(globalSplit); m_globalTable->setColumnCount(8); m_globalTable->setHorizontalHeaderLabels({"Merit", "Δ", "Digits", "Year", "Max", "Cert", "Discoverer", "p / published expression"});
    m_globalTable->setEditTriggers(QAbstractItemView::NoEditTriggers); m_globalTable->setSelectionBehavior(QAbstractItemView::SelectRows); m_globalTable->setSelectionMode(QAbstractItemView::SingleSelection); m_globalTable->setSortingEnabled(true); m_globalTable->verticalHeader()->hide(); m_globalTable->horizontalHeader()->setStretchLastSection(true);
    m_globalDetail = new QPlainTextEdit(globalSplit); m_globalDetail->setReadOnly(true); m_globalDetail->setPlaceholderText(QStringLiteral("Select an entry: decimal endpoints are never truncated here.")); globalSplit->setStretchFactor(0, 3); globalSplit->setStretchFactor(1, 2); globalRoot->addWidget(globalSplit, 1);

    auto* correlationLens = new QWidget(m_lenses); auto* correlationRoot = new QVBoxLayout(correlationLens); correlationRoot->setContentsMargins(0, 8, 0, 0); correlationRoot->setSpacing(10);
    auto* correlationTitle = new QLabel(QStringLiteral("FIND THE BLOCK THAT CONTAINS A SCIENTIFIC GAP"), correlationLens); correlationTitle->setObjectName(QStringLiteral("chainCardTitle")); correlationRoot->addWidget(correlationTitle);
    auto* correlationHelp = new QLabel(QStringLiteral(
        "Exact local correlation only. A blk*.dat header exposes hash, shift and serialized adder; "
        "the start prime and next prime are reconstructed locally. No merit, proximity, height guess, RPC or network match is used."), correlationLens);
    correlationHelp->setObjectName(QStringLiteral("chainHint")); correlationHelp->setWordWrap(true); correlationRoot->addWidget(correlationHelp);
    auto* correlationCard = new QFrame(correlationLens); correlationCard->setObjectName(QStringLiteral("chainCard"));
    auto* correlationFields = new QGridLayout(correlationCard); correlationFields->setContentsMargins(12, 10, 12, 10); correlationFields->setHorizontalSpacing(8); correlationFields->setVerticalSpacing(7);
    correlationFields->addWidget(new QLabel(QStringLiteral("BLOCK HASH / STREAM ORDINAL"), correlationCard), 0, 0);
    m_correlationIdentity = new QLineEdit(correlationCard); m_correlationIdentity->setPlaceholderText(QStringLiteral("64-hex block hash, or scan ordinal (height is not present in blk*.dat)")); correlationFields->addWidget(m_correlationIdentity, 0, 1, 1, 3);
    correlationFields->addWidget(new QLabel(QStringLiteral("START PRIME p"), correlationCard), 1, 0);
    m_correlationStartPrime = new QLineEdit(correlationCard); m_correlationStartPrime->setPlaceholderText(QStringLiteral("exact decimal p")); correlationFields->addWidget(m_correlationStartPrime, 1, 1);
    correlationFields->addWidget(new QLabel(QStringLiteral("GAP Δ"), correlationCard), 1, 2);
    m_correlationGap = new QLineEdit(correlationCard); m_correlationGap->setPlaceholderText(QStringLiteral("exact integer")); correlationFields->addWidget(m_correlationGap, 1, 3);
    m_correlationSearch = new QPushButton(QStringLiteral("SEARCH LOCAL INDEX"), correlationCard); correlationFields->addWidget(m_correlationSearch, 2, 1, 1, 2);
    auto* correlationClear = new QPushButton(QStringLiteral("CLEAR"), correlationCard); correlationFields->addWidget(correlationClear, 2, 3);
    m_correlationState = new QLabel(correlationLens); m_correlationState->setObjectName(QStringLiteral("chainHint")); m_correlationState->setWordWrap(true); correlationFields->addWidget(m_correlationState, 3, 0, 1, 4);
    correlationRoot->addWidget(correlationCard);
    auto* correlationSplit = new QSplitter(Qt::Horizontal, correlationLens); correlationSplit->setChildrenCollapsible(false);
    m_correlationTable = new QTableWidget(correlationSplit); m_correlationTable->setColumnCount(6); m_correlationTable->setHorizontalHeaderLabels({"Block hash", "Stream", "Start prime p", "Gap Δ", "File", "Offset"});
    m_correlationTable->setEditTriggers(QAbstractItemView::NoEditTriggers); m_correlationTable->setSelectionBehavior(QAbstractItemView::SelectRows); m_correlationTable->setSelectionMode(QAbstractItemView::SingleSelection); m_correlationTable->verticalHeader()->hide(); m_correlationTable->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch); m_correlationTable->horizontalHeader()->setSectionResizeMode(2, QHeaderView::Stretch);
    m_correlationDetail = new QPlainTextEdit(correlationSplit); m_correlationDetail->setReadOnly(true); m_correlationDetail->setPlaceholderText(QStringLiteral("Select an exact match for endpoint and source details.")); correlationSplit->setStretchFactor(0, 3); correlationSplit->setStretchFactor(1, 2); correlationRoot->addWidget(correlationSplit, 1);
    m_lenses->addTab(chainLens, QStringLiteral("CHAIN"));
    m_lenses->addTab(globalLens, QStringLiteral("GLOBAL GAPCOIN"));
    m_lenses->addTab(correlationLens, QStringLiteral("CORRELATION"));
    m_lenses->tabBar()->hide();

    auto* lensNavigation = new QFrame(this);
    lensNavigation->setObjectName(QStringLiteral("scienceLensNavigation"));
    auto* lensNavigationLayout = new QHBoxLayout(lensNavigation);
    lensNavigationLayout->setContentsMargins(7, 7, 7, 7);
    lensNavigationLayout->setSpacing(8);
    auto* lensGroup = new QButtonGroup(lensNavigation);
    lensGroup->setExclusive(true);
    const QStringList lensLabels{
        QStringLiteral("01  CHAIN INDEX\nLOCAL BLOCK FILES"),
        QStringLiteral("02  GAPCOIN ATLAS\nOFFICIAL DISCOVERIES"),
        QStringLiteral("03  GAP ↔ BLOCK MATCHES\nFIND ORIGIN BLOCK")};
    for (int index = 0; index < lensLabels.size(); ++index) {
        auto* button = new QPushButton(lensLabels.at(index), lensNavigation);
        button->setCheckable(true);
        button->setCursor(Qt::PointingHandCursor);
        button->setToolTip(index == 0
            ? QStringLiteral("Index local blk*.dat headers without per-block RPC calls.")
            : index == 1
                ? QStringLiteral("Explore every official Gapcoin-discovered Prime Gap List entry.")
                : QStringLiteral("Find the exact Gapcoin block that contains a scientific gap. Guessed matches are never shown.") );
        lensGroup->addButton(button, index);
        lensNavigationLayout->addWidget(button, 1);
        connect(button, &QPushButton::clicked, m_lenses,
                [this, index] { m_lenses->setCurrentIndex(index); });
    }
    lensGroup->button(0)->setChecked(true);
    connect(m_lenses, &QTabWidget::currentChanged, lensNavigation,
            [lensGroup](int index) {
        if (auto* button = lensGroup->button(index)) button->setChecked(true);
    });
    root->addWidget(lensNavigation);
    root->addWidget(m_lenses, 1);

    setStyleSheet(HorizonWorkspaceControlStyle() + QStringLiteral(
        "QWidget#blockchainScienceWorkspace{background:#02131a;color:#e8fffb;}"
        "QFrame#chainHero{background:#031820;border:1px solid #16515c;border-radius:14px;}"
        "QLabel#chainEyebrow{color:#48c8ed;font:600 9px monospace;}"
        "QLabel#chainTitle{color:#69efc5;font:700 22px monospace;}"
        "QLabel#chainSubtitle,QLabel#chainHint{color:#83b9c4;font:9px monospace;}"
        "QLabel#chainMetric{background:#062832;border:1px solid #24606d;border-radius:10px;padding:9px;color:#dffff8;font:700 10px monospace;}"
        "QFrame#chainCard{background:#041b23;border:1px solid #174b56;border-radius:14px;}"
        "QLabel#chainCardTitle{color:#ffad4a;font:700 10px monospace;}"
        "QFrame#scienceLensNavigation{background:#031820;border:1px solid #174b56;border-radius:12px;}"
        "QFrame#scienceLensNavigation QPushButton{background:#041b23;color:#78b9c6;"
        "border:1px solid #174b56;border-radius:10px;text-align:left;padding:7px 14px;}"
        "QFrame#scienceLensNavigation QPushButton:hover{background:#082a32;color:#e8fffb;}"
        "QFrame#scienceLensNavigation QPushButton:checked{background:#0a3535;color:#69efc5;"
        "border-color:#69efc5;border-left:4px solid #ffad4a;}"
        "QTabWidget#scienceLenses::pane{border:0;background:transparent;}"));

    connect(browse, &QPushButton::clicked, this, [this] {
        const QString path = QFileDialog::getExistingDirectory(this, QStringLiteral("Select Gapcoin blocks directory"), m_path->text());
        if (!path.isEmpty()) m_path->setText(QDir::toNativeSeparators(path));
    });
    connect(m_scan, &QPushButton::clicked, this, [this] { startScan(); });
    connect(m_cancelButton, &QPushButton::clicked, this, [this] { cancelScan(); });
    connect(m_table, &QTableWidget::itemSelectionChanged, this, [this] { showSelectedHeader(); });
    connect(m_globalTable, &QTableWidget::itemSelectionChanged, this, [this] { showSelectedGlobalGap(); });
    connect(m_correlationSearch, &QPushButton::clicked, this, [this] { searchCorrelation(); });
    connect(correlationClear, &QPushButton::clicked, this, [this] { m_correlationIdentity->clear(); m_correlationStartPrime->clear(); m_correlationGap->clear(); searchCorrelation(); });
    connect(m_correlationTable, &QTableWidget::itemSelectionChanged, this, [this] {
        const int row = m_correlationTable->currentRow();
        if (row < 0 || row >= m_correlationTable->rowCount()) { m_correlationDetail->clear(); return; }
        const int sourceRow = m_correlationTable->item(row, 0)->data(Qt::UserRole).toInt();
        if (sourceRow < 0 || sourceRow >= m_report.retained.size()) return;
        const auto& record = m_report.retained.at(sourceRow);
        const DirectBlockGapCoordinates coordinates = DecodeDirectBlockGap(record);
        m_correlationDetail->setPlainText(QStringLiteral("EXACT LOCAL GAP ↔ BLOCK MATCH\n\nBLOCK HASH    %1\nSTREAM        %2\nSOURCE        %3 @ %4\nSTART PRIME p  %5\nNEXT PRIME q   %6\nGAP Δ          %7\n\nIdentity is exact against the local header bytes. Network submission status is not represented here.")
            .arg(record.blockHash).arg(record.streamOrdinal).arg(record.fileName).arg(record.frameOffset)
            .arg(coordinates.available ? coordinates.startPrime : QStringLiteral("UNAVAILABLE"))
            .arg(coordinates.available ? coordinates.nextPrime : coordinates.error)
            .arg(coordinates.available ? QString::number(coordinates.gapSize) : QStringLiteral("UNAVAILABLE")));
    });
    connect(pglBrowse, &QPushButton::clicked, this, [this] { const QString path = QFileDialog::getOpenFileName(this, QStringLiteral("Select Prime Gap List snapshot"), m_pglPath->text(), QStringLiteral("Prime Gap List SQL (allgaps.sql);;SQL (*.sql)")); if (!path.isEmpty()) m_pglPath->setText(QDir::toNativeSeparators(path)); });
    connect(pglLoad, &QPushButton::clicked, this, [this] { loadPrimeGapList(); });
    connect(m_pglSync, &QPushButton::clicked, this, [this] { syncPrimeGapList(true); });
    connect(customButton, &QPushButton::clicked, this, [this] { m_meritBand = PrimeGapListMeritBand::Custom; refreshGlobalCatalog(); });
    applyReport({});
    refreshCorrelationLens();
    // The prime-gap catalogue can be very large. Loading it before the mining
    // window's first frame delays process autostart, so catalogue hydration is
    // explicit from the science workspace instead of part of application boot.
}

BlockchainScienceWorkspace::~BlockchainScienceWorkspace()
{
    m_cancel.store(true, std::memory_order_relaxed);
    if (m_worker) { m_worker->quit(); m_worker->wait(); }
}

void BlockchainScienceWorkspace::setBlocksDirectory(const QString& path) { m_path->setText(path); }
QString BlockchainScienceWorkspace::blocksDirectory() const { return m_path->text().trimmed(); }

void BlockchainScienceWorkspace::startScan()
{
    if (m_worker) return;
    m_cancel.store(false, std::memory_order_relaxed);
    m_scan->setEnabled(false); m_cancelButton->setEnabled(true); m_path->setEnabled(false);
    m_state->setText(QStringLiteral("SCANNING READ-ONLY · miner priority is unchanged"));
    const QString path = blocksDirectory();
    QPointer<BlockchainScienceWorkspace> guard(this);
    m_worker = QThread::create([guard, path] {
        auto progress = [guard](quint64 frames, quint64 bytes) {
            if (!guard) return;
            QMetaObject::invokeMethod(guard, [guard, frames, bytes] {
                if (guard) guard->m_state->setText(QStringLiteral("INDEXING · %1 headers · %2 MiB mapped")
                    .arg(frames).arg(bytes / (1024 * 1024)));
            }, Qt::QueuedConnection);
        };
        DirectBlockScanReport report = ScanGapcoinBlockFilesReadOnly(path, 4096,
            guard ? &guard->m_cancel : nullptr, progress);
        if (guard) QMetaObject::invokeMethod(guard, [guard, report = std::move(report)]() mutable {
            if (guard) guard->applyReport(std::move(report));
        }, Qt::QueuedConnection);
    });
    connect(m_worker, &QThread::finished, this, [this] {
        m_worker->deleteLater(); m_worker = nullptr;
        m_scan->setEnabled(true); m_cancelButton->setEnabled(false); m_path->setEnabled(true);
    });
    m_worker->start(QThread::LowPriority);
}

void BlockchainScienceWorkspace::cancelScan()
{
    m_cancel.store(true, std::memory_order_relaxed);
    m_cancelButton->setEnabled(false);
    m_state->setText(QStringLiteral("CANCELLING AT THE NEXT BLOCK-FILE BOUNDARY"));
}

void BlockchainScienceWorkspace::applyReport(DirectBlockScanReport report)
{
    m_report = std::move(report);
    m_sourceMetric->setText(QStringLiteral("SOURCE\nDIRECT blk*.dat"));
    m_chainMetric->setText(QStringLiteral("HEADERS INDEXED\n%1").arg(m_report.framesParsed));
    m_latencyMetric->setText(QStringLiteral("SCAN WALL\n%1 ms").arg(m_report.elapsedMilliseconds));
    m_table->setRowCount(m_report.retained.size());
    for (int row = 0; row < m_report.retained.size(); ++row) {
        const auto& record = m_report.retained.at(row);
        const QStringList values{QString::number(record.streamOrdinal),
            record.blockUtc.toUTC().toString("yyyy-MM-dd HH:mm:ss"), QString::number(record.shift),
            readableDifficulty(record.difficultyQ48), record.blockHash,
            QStringLiteral("%1 @ %2").arg(record.fileName).arg(record.frameOffset),
            QString::number(record.blockBytes)};
        for (int column = 0; column < values.size(); ++column)
            m_table->setItem(row, column, new QTableWidgetItem(values.at(column)));
    }
    if (m_report.cancelled) m_state->setText(QStringLiteral("CANCELLED · partial index retained explicitly"));
    else if (!m_report.errors.isEmpty()) m_state->setText(QStringLiteral("FAIL-CLOSED · %1").arg(m_report.errors.constFirst()));
    else if (m_report.framesParsed == 0) m_state->setText(QStringLiteral("IDLE · select a wallet blocks directory"));
    else m_state->setText(QStringLiteral("READY · %1 files · %2 retained headers · %3 incomplete active tails")
        .arg(m_report.filesVisited).arg(m_report.retained.size()).arg(m_report.incompleteTails));
    if (m_table->rowCount()) { m_table->selectRow(m_table->rowCount() - 1); showSelectedHeader(); }
    refreshCorrelationLens();
}

void BlockchainScienceWorkspace::showSelectedHeader()
{
    const int row = m_table->currentRow();
    if (row < 0 || row >= m_report.retained.size()) { m_detail->clear(); return; }
    const auto& record = m_report.retained.at(row);
    m_detail->setPlainText(QStringLiteral(
        "DIRECT BLOCK HEADER\n\nNETWORK       %1\nSTREAM        %2\nUTC           %3\nBLOCK HASH    %4\nPREVIOUS HASH %5\nSHIFT         %6\nNETWORK DIFF  %7\nNONCE         %8\nADDER BYTES   %9\nADDER HEX     %10\nSOURCE        %11 @ %12\nBLOCK BYTES   %13\n\n"
        "SCIENTIFIC ENRICHMENT\nEndpoint reconstruction and nearest-prime proof are computed lazily; "
        "no unverified value is inferred by this header index.")
        .arg(record.network).arg(record.streamOrdinal)
        .arg(record.blockUtc.toUTC().toString(Qt::ISODateWithMs), record.blockHash,
             record.previousHash).arg(record.shift).arg(readableDifficulty(record.difficultyQ48))
        .arg(record.nonce).arg(record.adderBytes).arg(record.adderHex).arg(record.fileName)
        .arg(record.frameOffset).arg(record.blockBytes));
}

void BlockchainScienceWorkspace::loadPrimeGapList()
{
    const QString path = m_pglPath->text().trimmed();
    if (path.isEmpty()) { m_globalState->setText(QStringLiteral("SELECT A LOCAL allgaps.sql SNAPSHOT FIRST")); return; }
    QFile source(path);
    if (!source.open(QIODevice::ReadOnly | QIODevice::Text)) { m_globalState->setText(QStringLiteral("FAIL-CLOSED · cannot open local snapshot read-only")); return; }
    m_globalCatalog.clear();
    const PrimeGapListParseReport report = m_globalCatalog.ingestSql(&source);
    m_globalState->setText(QStringLiteral("LOCAL SNAPSHOT · %1 GAPCOIN ENTRIES · %2 DUPLICATES · %3 REJECTED · %4 MiB SCANNED")
        .arg(report.accepted).arg(report.duplicates).arg(report.rejected).arg(source.size() / (1024 * 1024)));
    refreshGlobalCatalog(); refreshCorrelationLens();
}

void BlockchainScienceWorkspace::syncPrimeGapList(bool force)
{
    if (m_pglReply) return;
    QSettings settings;
    const QDateTime fetched = settings.value(
        QStringLiteral("horizon/science/pgl/fetched-utc")).toDateTime().toUTC();
    if (!force && QFileInfo::exists(m_pglCachePath) && fetched.isValid() &&
        fetched.secsTo(QDateTime::currentDateTimeUtc()) < 24 * 60 * 60) {
        m_pglPath->setText(QDir::toNativeSeparators(m_pglCachePath));
        loadPrimeGapList();
        return;
    }
    if (!m_pglNetwork) m_pglNetwork = new QNetworkAccessManager(this);
    QNetworkRequest request(QUrl(QString::fromLatin1(kPrimeGapListUrl)));
    request.setAttribute(QNetworkRequest::RedirectPolicyAttribute,
                         QNetworkRequest::NoLessSafeRedirectPolicy);
    request.setTransferTimeout(30000);
    request.setRawHeader("User-Agent", "GapMiner-Horizon/1.1 Gap-Science");
    const QByteArray etag = settings.value(
        QStringLiteral("horizon/science/pgl/etag")).toByteArray();
    const QByteArray modified = settings.value(
        QStringLiteral("horizon/science/pgl/last-modified")).toByteArray();
    if (!etag.isEmpty()) request.setRawHeader("If-None-Match", etag);
    if (!modified.isEmpty()) request.setRawHeader("If-Modified-Since", modified);
    m_globalState->setText(QStringLiteral("SYNCING OFFICIAL PRIME GAP LIST · MINING IS NOT BLOCKED"));
    m_pglSync->setEnabled(false);
    m_pglReply = m_pglNetwork->get(request);
    connect(m_pglReply, &QNetworkReply::downloadProgress, this,
            [this](qint64 received, qint64 total) {
        if (received > kMaxPrimeGapListBytes) {
            m_pglReply->abort();
            return;
        }
        m_globalState->setText(QStringLiteral("SYNCING OFFICIAL · %1 / %2 MiB")
            .arg(received / (1024 * 1024))
            .arg(total > 0 ? QString::number(total / (1024 * 1024)) : QStringLiteral("?")));
    });
    connect(m_pglReply, &QNetworkReply::finished, this,
            [this] { finishPrimeGapListSync(); });
}

void BlockchainScienceWorkspace::finishPrimeGapListSync()
{
    QNetworkReply* reply = m_pglReply;
    m_pglReply = nullptr;
    m_pglSync->setEnabled(true);
    if (!reply) return;
    const int status = reply->attribute(
        QNetworkRequest::HttpStatusCodeAttribute).toInt();
    const auto useCache = [this](const QString& reason) {
        if (QFileInfo::exists(m_pglCachePath)) {
            m_pglPath->setText(QDir::toNativeSeparators(m_pglCachePath));
            loadPrimeGapList();
            m_globalState->setText(m_globalState->text() +
                QStringLiteral(" · CACHED AFTER %1").arg(reason));
        } else {
            m_globalState->setText(QStringLiteral("OFFICIAL SYNC FAILED · %1 · NO VALID CACHE")
                .arg(reason));
        }
    };
    if (status == 304) {
        QSettings settings;
        settings.setValue(QStringLiteral("horizon/science/pgl/fetched-utc"),
                          QDateTime::currentDateTimeUtc());
        useCache(QStringLiteral("NOT MODIFIED"));
        reply->deleteLater();
        return;
    }
    if (reply->error() != QNetworkReply::NoError) {
        useCache(reply->errorString());
        reply->deleteLater();
        return;
    }
    const QByteArray bytes = reply->readAll();
    if (bytes.isEmpty() || bytes.size() > kMaxPrimeGapListBytes) {
        useCache(QStringLiteral("INVALID DOWNLOAD SIZE"));
        reply->deleteLater();
        return;
    }
    QBuffer validationBuffer;
    validationBuffer.setData(bytes);
    validationBuffer.open(QIODevice::ReadOnly);
    PrimeGapListCatalog validationCatalog;
    const PrimeGapListParseReport validation = validationCatalog.ingestSql(&validationBuffer);
    if (validation.accepted < 100 || validation.rejected > 32) {
        useCache(QStringLiteral("CATALOGUE VALIDATION REJECTED"));
        reply->deleteLater();
        return;
    }
    QDir().mkpath(QFileInfo(m_pglCachePath).absolutePath());
    QSaveFile output(m_pglCachePath);
    if (!output.open(QIODevice::WriteOnly) || output.write(bytes) != bytes.size() ||
        !output.commit()) {
        useCache(QStringLiteral("ATOMIC CACHE COMMIT FAILED"));
        reply->deleteLater();
        return;
    }
    QSettings settings;
    settings.setValue(QStringLiteral("horizon/science/pgl/fetched-utc"),
                      QDateTime::currentDateTimeUtc());
    settings.setValue(QStringLiteral("horizon/science/pgl/etag"),
                      reply->rawHeader("ETag"));
    settings.setValue(QStringLiteral("horizon/science/pgl/last-modified"),
                      reply->rawHeader("Last-Modified"));
    settings.setValue(QStringLiteral("horizon/science/pgl/sha256"),
        QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
    settings.sync();
    m_pglPath->setText(QDir::toNativeSeparators(m_pglCachePath));
    loadPrimeGapList();
    m_globalState->setText(m_globalState->text() + QStringLiteral(" · OFFICIAL CACHE UPDATED"));
    reply->deleteLater();
}

void BlockchainScienceWorkspace::refreshGlobalCatalog()
{
    if (!m_globalTable) return;
    const auto rows = m_globalCatalog.filtered(m_meritBand, m_customMerit ? m_customMerit->value() : 0.0);
    m_globalTable->setSortingEnabled(false); m_globalTable->setRowCount(rows.size());
    for (int row = 0; row < rows.size(); ++row) {
        const auto& gap = rows.at(row); const QStringList values{QString::number(gap.merit, 'f', 6), QString::number(gap.gapSize), QString::number(gap.primeDigits), QString::number(gap.year), gap.isMax ? "YES" : "NO", gap.gapCertificate, gap.discoverer, gap.startPrime};
        for (int col = 0; col < values.size(); ++col) { auto* item = new QTableWidgetItem(values.at(col)); item->setData(Qt::UserRole, gap.stableKey()); m_globalTable->setItem(row, col, item); }
    }
    m_globalTable->setSortingEnabled(true); m_globalDetail->clear();
}

void BlockchainScienceWorkspace::showSelectedGlobalGap()
{
    const int row = m_globalTable ? m_globalTable->currentRow() : -1; if (row < 0) return;
    const auto* item = m_globalTable->item(row, 0); if (!item) return; const QString key = item->data(Qt::UserRole).toString();
    for (const auto& gap : m_globalCatalog.entries()) if (gap.stableKey() == key) {
        const QString rightPrime = gap.hasDecimalStartPrime()
            ? addGapToDecimal(gap.startPrime, gap.gapSize)
            : QStringLiteral("UNRESOLVED · published p is a structured expression");
        const QString correlationText = gap.hasDecimalStartPrime()
            ? QStringLiteral("Exact p and Δ loaded in CORRELATION; press SEARCH LOCAL INDEX.")
            : QStringLiteral("Published p is an expression; enter an exact decimal endpoint to search.");
        QString detail = QStringLiteral("PRIME GAP LIST · GLOBAL GAPCOIN\n\nKEY          %1\nDISCOVERER   %2\nYEAR         %3\nMERIT        M%4\nGAP Δ        %5\nPRIME DIGITS %6\nMAXIMAL      %7\nCERTIFICATE  %8\n\nLEFT PRIME p\n%9\n\nRIGHT PRIME q = p + Δ\n%10\n\nPROVENANCE\nLocal allgaps.sql snapshot. No blockchain height/hash is claimed by this source.\n\nCORRELATION\n%11");
        detail = detail.arg(key, gap.discoverer).arg(gap.year).arg(gap.merit, 0, 'f', 12)
            .arg(gap.gapSize).arg(gap.primeDigits)
            .arg(gap.isMax ? QStringLiteral("yes") : QStringLiteral("no"))
            .arg(gap.gapCertificate).arg(gap.startPrime).arg(rightPrime).arg(correlationText);
        m_globalDetail->setPlainText(detail);
        if (gap.hasDecimalStartPrime()) {
            m_correlationStartPrime->setText(gap.startPrime);
            m_correlationGap->setText(QString::number(gap.gapSize));
        } else {
            m_correlationStartPrime->clear();
            m_correlationGap->clear();
        }
        return;
    }
}

void BlockchainScienceWorkspace::refreshCorrelationLens()
{
    if (!m_correlationState) return;
    m_correlationTable->setRowCount(0);
    m_correlationDetail->clear();
    m_correlationState->setText(QStringLiteral(
        "%1 official entries and %2 local headers available. Enter at least one exact identity or endpoint; "
        "height is unavailable in the blk*.dat payload and is never invented.")
        .arg(m_globalCatalog.entries().size()).arg(m_report.retained.size()));
}

void BlockchainScienceWorkspace::searchCorrelation()
{
    if (!m_correlationTable) return;
    const QString identity = m_correlationIdentity->text().trimmed();
    const QString start = m_correlationStartPrime->text().trimmed();
    const QString gapText = m_correlationGap->text().trimmed();
    const bool hasIdentity = !identity.isEmpty();
    const bool hasStart = !start.isEmpty();
    const bool hasGap = !gapText.isEmpty();
    if (!hasIdentity && !hasStart && !hasGap) {
        m_correlationTable->setRowCount(0);
        refreshCorrelationLens();
        return;
    }
    bool identityIsHash = false;
    quint64 identityOrdinal = 0;
    if (hasIdentity) {
        identityIsHash = identity.size() == 64;
        if (identityIsHash) {
            for (const QChar c : identity) {
                const QChar lower = c.toLower();
                if (!((lower >= u'0' && lower <= u'9') || (lower >= u'a' && lower <= u'f'))) {
                    m_correlationState->setText(QStringLiteral("INVALID · block hash must be exactly 64 hexadecimal characters"));
                    m_correlationTable->setRowCount(0); return;
                }
            }
        } else {
            bool ok = false; identityOrdinal = identity.toULongLong(&ok);
            if (!ok) {
                m_correlationState->setText(QStringLiteral("INVALID · identity must be a 64-hex hash or a decimal stream ordinal"));
                m_correlationTable->setRowCount(0); return;
            }
        }
    }
    if (hasStart) {
        for (const QChar c : start) if (c < u'0' || c > u'9') {
            m_correlationState->setText(QStringLiteral("INVALID · start prime must be an exact decimal integer"));
            m_correlationTable->setRowCount(0); return;
        }
    }
    bool gapOk = false;
    const qint64 requestedGap = hasGap ? gapText.toLongLong(&gapOk) : -1;
    if (hasGap && (!gapOk || requestedGap <= 0)) {
        m_correlationState->setText(QStringLiteral("INVALID · gap must be a positive decimal integer"));
        m_correlationTable->setRowCount(0); return;
    }
    m_correlationTable->setRowCount(0);
    for (int sourceRow = 0; sourceRow < m_report.retained.size(); ++sourceRow) {
        const auto& record = m_report.retained.at(sourceRow);
        if (hasIdentity && (identityIsHash ? record.blockHash.compare(identity, Qt::CaseInsensitive) != 0 : record.streamOrdinal != identityOrdinal)) continue;
        DirectBlockGapCoordinates coordinates;
        const bool needCoordinates = hasStart || hasGap;
        if (needCoordinates) {
            coordinates = DecodeDirectBlockGap(record);
            if (!coordinates.available || (hasStart && coordinates.startPrime != start) ||
                (hasGap && coordinates.gapSize != static_cast<quint64>(requestedGap))) continue;
        }
        const int row = m_correlationTable->rowCount();
        m_correlationTable->insertRow(row);
        const QStringList values{
            record.blockHash, QString::number(record.streamOrdinal),
            needCoordinates && coordinates.available ? coordinates.startPrime : QStringLiteral("IDENTITY ONLY"),
            needCoordinates && coordinates.available ? QString::number(coordinates.gapSize) : QStringLiteral("—"),
            record.fileName, QString::number(record.frameOffset)};
        for (int column = 0; column < values.size(); ++column) {
            auto* item = new QTableWidgetItem(values.at(column));
            item->setData(Qt::UserRole, sourceRow);
            m_correlationTable->setItem(row, column, item);
        }
    }
    if (m_correlationTable->rowCount() == 0) {
        m_correlationState->setText(QStringLiteral("NO EXACT LOCAL MATCH · no association was inferred"));
    } else {
        m_correlationState->setText(QStringLiteral("%1 EXACT LOCAL MATCH%2 · endpoint equality and requested identity filters applied")
            .arg(m_correlationTable->rowCount()).arg(m_correlationTable->rowCount() == 1 ? QString{} : QStringLiteral("ES")));
        m_correlationTable->selectRow(0);
    }
}
