#include "archive_export_workspace.h"
#include "horizon_workspace_style.h"
#include "prime_gap_list_catalog.h"

#include <QApplication>
#include <QClipboard>
#include <QComboBox>
#include <QButtonGroup>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSet>
#include <QSplitter>
#include <QStandardPaths>
#include <QStackedWidget>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QUuid>
#include <QVBoxLayout>

#include <algorithm>

#ifdef Q_OS_WIN
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {
QString sha256File(const QString& path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    QCryptographicHash hash(QCryptographicHash::Sha256);
    while (!file.atEnd()) hash.addData(file.read(1024 * 1024));
    return QString::fromLatin1(hash.result().toHex());
}

QJsonObject recordJson(const GapScienceRecord& record)
{
    QJsonObject object{{"history_id", record.id},
                       {"observed_utc", record.discoveredUtc.toUTC().toString(Qt::ISODateWithMs)},
                       {"endpoint_left", record.leftEndpoint},
                       {"endpoint_right", record.rightEndpoint},
                       {"exact_gap", QString::number(record.gap)},
                       {"merit_decimal", QString::number(record.merit, 'g', 17)},
                       {"compute_shift", record.shift},
                       {"proof_state", record.proofStatus},
                       {"epistemic_status", record.epistemicStatus},
                       {"certificate_kind", record.certificateKind},
                       {"run_id", record.runId},
                       {"device_id", record.device}};
    if (record.height >= 0) object.insert("block_height", QString::number(record.height));
    if (!record.blockHash.isEmpty()) object.insert("block_hash", record.blockHash);
    if (!record.recoveryNote.isEmpty()) object.insert("recovery_note", record.recoveryNote);
    return object;
}

bool atomicCreateOnly(const QString& finalPath, const QByteArray& bytes, QString* error)
{
    const QFileInfo target(finalPath);
    QDir directory = target.dir();
    if (!directory.exists() || target.fileName().isEmpty()) {
        if (error) *error = QStringLiteral("EXPORT DIRECTORY DOES NOT EXIST");
        return false;
    }
    if (QFileInfo::exists(finalPath)) {
        if (error) *error = QStringLiteral("REFUSING TO OVERWRITE AN EXISTING ARTIFACT");
        return false;
    }
    const QString stage = directory.filePath(
        QStringLiteral(".%1.%2.staging")
            .arg(target.fileName(), QUuid::createUuid().toString(QUuid::WithoutBraces)));
    QFile file(stage);
    if (!file.open(QIODevice::WriteOnly | QIODevice::NewOnly) ||
        file.write(bytes) != bytes.size() || !file.flush()) {
        file.close();
        QFile::remove(stage);
        if (error) *error = QStringLiteral("DURABLE STAGING WRITE FAILED");
        return false;
    }
#ifdef Q_OS_WIN
    const bool durable = _commit(file.handle()) == 0;
#else
    const bool durable = ::fsync(file.handle()) == 0;
#endif
    if (!durable) {
        file.close();
        QFile::remove(stage);
        if (error) *error = QStringLiteral("OS DURABILITY BARRIER FAILED");
        return false;
    }
    file.close();
    if (!QFile::rename(stage, finalPath)) {
        QFile::remove(stage);
        if (error) *error = QStringLiteral("ATOMIC CREATE-ONLY PUBLICATION FAILED");
        return false;
    }
    QFile published(finalPath);
    if (!published.open(QIODevice::ReadOnly) || published.readAll() != bytes) {
        if (error) *error = QStringLiteral("POST-PUBLICATION BYTE VERIFICATION FAILED");
        return false;
    }
    return true;
}

QString friendlyDeviceName(const QString& device)
{
    const QString value = device.trimmed();
    if (value.startsWith(QStringLiteral("GPU-"), Qt::CaseInsensitive)) {
        return QStringLiteral("GPU · …%1").arg(value.right(8));
    }
    static const QRegularExpression cpu(QStringLiteral("^CPU-R4-(\\d+)$"),
                                        QRegularExpression::CaseInsensitiveOption);
    const auto match = cpu.match(value);
    if (match.hasMatch()) return QStringLiteral("CPU socket %1").arg(match.captured(1));
    // Device identifiers are deliberately kept out of the table's primary
    // label.  The complete identifier remains available as the item tooltip.
    if (value.size() > 20)
        return QStringLiteral("Compute · …%1").arg(value.right(8));
    return value.isEmpty() ? QStringLiteral("Unknown resource") : value;
}

QString canonicalPublicationStatus(const QString& value)
{
    const QString status = value.trimmed().toUpper().replace(u'_', u' ');
    static const QSet<QString> allowed{
        QStringLiteral("ELIGIBLE"),
        QStringLiteral("BUNDLE READY"),
        QStringLiteral("PENDING REVIEW"),
        QStringLiteral("ACCEPTED"),
        QStringLiteral("REJECTED"),
        QStringLiteral("PUBLISHED"),
        QStringLiteral("UNKNOWN")};
    if (status == QLatin1String("PUBLICATION ELIGIBLE")) return QStringLiteral("ELIGIBLE");
    if (status == QLatin1String("PENDING")) return QStringLiteral("PENDING REVIEW");
    if (status == QLatin1String("LISTED")) return QStringLiteral("PUBLISHED");
    return allowed.contains(status) ? status : QString{};
}

bool publicationCanBeChecked(const QString& status)
{
    return status == QLatin1String("PENDING REVIEW") || status == QLatin1String("ACCEPTED");
}

bool publicationTransitionAllowed(const QString& previous, const QString& next)
{
    if (previous.isEmpty())
        return next == QLatin1String("ELIGIBLE") ||
               next == QLatin1String("BUNDLE READY") ||
               next == QLatin1String("PENDING REVIEW") ||
               next == QLatin1String("UNKNOWN");
    if (previous == next) return true;
    if (previous == QLatin1String("ELIGIBLE"))
        return next == QLatin1String("BUNDLE READY") ||
               next == QLatin1String("PENDING REVIEW");
    if (previous == QLatin1String("BUNDLE READY"))
        return next == QLatin1String("PENDING REVIEW");
    if (previous == QLatin1String("PENDING REVIEW"))
        return next == QLatin1String("ACCEPTED") ||
               next == QLatin1String("REJECTED") ||
               next == QLatin1String("PUBLISHED");
    if (previous == QLatin1String("ACCEPTED"))
        return next == QLatin1String("PUBLISHED") || next == QLatin1String("REJECTED");
    return false;
}
}

QString HorizonDiscovererName(const QString& userName, QString* error)
{
    const QString trimmed = userName.trimmed();
    static const QRegularExpression allowed(QStringLiteral("^[^\\x00-\\x1f\\x7f()]{1,64}$"));
    if (trimmed.isEmpty()) return QStringLiteral("gapcoin");
    if (!allowed.match(trimmed).hasMatch() || trimmed.compare(QStringLiteral("gapcoin"), Qt::CaseInsensitive) == 0) {
        if (error) *error = QStringLiteral("DISCOVERER NAME MUST BE 1–64 CHARACTERS WITHOUT CONTROL CHARACTERS OR PARENTHESES");
        return {};
    }
    return QStringLiteral("%1 (gapcoin)").arg(trimmed);
}

QString HorizonPublicationDisplayStatus(const QString& status)
{
    const QString canonical = canonicalPublicationStatus(status);
    if (canonical.isEmpty()) return QStringLiteral("NOT ELIGIBLE");
    return canonical;
}

QString HorizonPublicationActionGuidance(const QString& status,
                                         bool snapshotAvailable)
{
    const QString canonical = canonicalPublicationStatus(status);
    if (canonical.isEmpty())
        return QStringLiteral("NOT ELIGIBLE · No Prime Gap List qualification evidence is recorded for this discovery.");
    if (canonical == QLatin1String("ELIGIBLE"))
        return QStringLiteral("ELIGIBLE · Generate the evidence bundle to make this discovery review-ready.");
    if (canonical == QLatin1String("BUNDLE READY"))
        return QStringLiteral("BUNDLE READY · Prime Gap List review is an explicit user action.");
    if (canonical == QLatin1String("REJECTED"))
        return QStringLiteral("FINAL · Prime Gap List review rejected this discovery. No recheck is required.");
    if (canonical == QLatin1String("PUBLISHED"))
        return QStringLiteral("FINAL · The discovery is present in the official Prime Gap List. No action is required.");
    if (canonical == QLatin1String("UNKNOWN"))
        return QStringLiteral("UNKNOWN · Prime Gap List evidence is incomplete; inspect the custody record.");
    if (!snapshotAvailable)
        return QStringLiteral("MANUAL CHECK UNAVAILABLE · Sync the official Prime Gap List in Gap Science first. Horizon never polls publication status automatically.");
    if (canonical == QLatin1String("ACCEPTED"))
        return QStringLiteral("MANUAL RECHECK REQUIRED · Accepted by Prime Gap List review but not yet published. Horizon does not poll automatically.");
    return QStringLiteral("MANUAL RECHECK REQUIRED · Horizon does not poll automatically while Prime Gap List review is pending. Select a checked row and click CHECK SELECTED when you want to refresh it.");
}

ArchiveExportWorkspace::ArchiveExportWorkspace(QWidget* parent) : QWidget(parent)
{
    setObjectName(QStringLiteral("archiveExportWorkspace"));
    setAttribute(Qt::WA_StyledBackground, true);
    m_primeGapListSnapshotPath = QDir(QStandardPaths::writableLocation(
        QStandardPaths::AppLocalDataLocation)).filePath(
            QStringLiteral("science/prime-gap-list/allgaps.sql"));
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(26, 20, 26, 22);
    root->setSpacing(12);

    auto* hero = new QFrame(this);
    hero->setObjectName(QStringLiteral("archiveHero"));
    auto* heroLayout = new QVBoxLayout(hero);
    heroLayout->setContentsMargins(20, 15, 20, 15);
    auto* eyebrow = new QLabel(QStringLiteral("LOSSLESS CUSTODY · p  +  Δ  +  q  →  PROOF"), hero);
    eyebrow->setObjectName(QStringLiteral("archiveEyebrow"));
    auto* title = new QLabel(QStringLiteral("ARCHIVE & EXPORT"), hero);
    title->setObjectName(QStringLiteral("archiveTitle"));
    auto* subtitle = new QLabel(QStringLiteral(
        "Preserve every exact gap, inspect every hand-off and export one selected gap at a time. "
        "Prime Gap List publication is never automatic."), hero);
    subtitle->setObjectName(QStringLiteral("archiveSubtitle"));
    subtitle->setWordWrap(true);
    heroLayout->addWidget(eyebrow);
    heroLayout->addWidget(title);
    heroLayout->addWidget(subtitle);
    root->addWidget(hero);

    auto* metrics = new QHBoxLayout;
    metrics->setSpacing(10);
    m_custody = new QLabel(this);
    m_identity = new QLabel(this);
    m_lastSeal = new QLabel(this);
    for (QLabel* metric : {m_custody, m_identity, m_lastSeal}) {
        metric->setObjectName(QStringLiteral("archiveMetric"));
        metric->setAlignment(Qt::AlignCenter);
        metrics->addWidget(metric, 1);
    }
    root->addLayout(metrics);

    auto* route = new QFrame(this);
    route->setObjectName(QStringLiteral("archiveCard"));
    auto* routeLayout = new QVBoxLayout(route);
    routeLayout->setContentsMargins(18, 14, 18, 16);
    auto* routeTitle = new QLabel(QStringLiteral("SELECT ONE DISCOVERY · BUILD ONE EVIDENCE PACKAGE"), route);
    routeTitle->setObjectName(QStringLiteral("archiveCardTitle"));
    auto* routeRow = new QHBoxLayout;
    m_record = new QComboBox(route);
    m_record->setMinimumContentsLength(36);
    m_generate = new QPushButton(QStringLiteral("GENERATE BUNDLE"), route);
    m_generate->setToolTip(QStringLiteral(
        "Generate the one-gap JSON evidence bundle here without opening a file dialog or contacting a website."));
    routeRow->addWidget(m_record, 1);
    routeRow->addWidget(m_generate);
    m_selectedSummary = new QLabel(route);
    m_bundlePreview = new QPlainTextEdit(route);
    m_bundlePreview->setReadOnly(true);
    m_bundlePreview->setPlaceholderText(QStringLiteral(
        "Generate the selected gap's evidence bundle to inspect its exact JSON here."));
    m_bundlePreview->setMinimumHeight(170);
    auto* bundleActions = new QHBoxLayout;
    m_copy = new QPushButton(QStringLiteral("COPY JSON"), route);
    m_export = new QPushButton(QStringLiteral("EXPORT JSON"), route);
    m_copy->setToolTip(QStringLiteral("Copy the exact generated JSON bytes to the clipboard."));
    m_export->setToolTip(QStringLiteral(
        "Save the exact generated JSON as a new create-only file. This is the only action that opens a file dialog."));
    bundleActions->addStretch(1);
    bundleActions->addWidget(m_copy);
    bundleActions->addWidget(m_export);
    m_selectedSummary->setObjectName(QStringLiteral("archiveHint"));
    m_selectedSummary->setWordWrap(true);
    routeLayout->addWidget(routeTitle);
    routeLayout->addLayout(routeRow);
    routeLayout->addWidget(m_selectedSummary);
    routeLayout->addWidget(m_bundlePreview);
    routeLayout->addLayout(bundleActions);

    auto* catalogue = new QFrame(this);
    catalogue->setObjectName(QStringLiteral("archiveCard"));
    auto* catalogueLayout = new QVBoxLayout(catalogue);
    catalogueLayout->setContentsMargins(18, 14, 18, 16);
    auto* catalogueTitle = new QLabel(QStringLiteral("DURABLE EXACT DISCOVERIES · SEARCH, COMPARE, INSPECT"), catalogue);
    catalogueTitle->setObjectName(QStringLiteral("archiveCardTitle"));
    auto* filters = new QHBoxLayout;
    m_search = new QLineEdit(catalogue);
    m_search->setPlaceholderText(QStringLiteral("Search endpoint, run, device, ID…"));
    m_minimumMerit = new QDoubleSpinBox(catalogue);
    m_minimumMerit->setRange(0.0, 100000.0);
    m_minimumMerit->setDecimals(3);
    m_minimumMerit->setPrefix(QStringLiteral("M ≥ "));
    m_minimumMerit->setToolTip(QStringLiteral(
        "Show only locally preserved gaps whose merit is at least this value. "
        "This display filter never deletes, exports or publishes a gap."));
    m_proofFilter = new QComboBox(catalogue);
    m_proofFilter->addItem(QStringLiteral("All proof states"), QString{});
    m_proofFilter->setItemData(0, QStringLiteral(
        "Show every preserved mathematical gap regardless of its network submission state."),
        Qt::ToolTipRole);
    const QVector<QPair<QString, QString>> proofStates{
        {QStringLiteral("observed_local"), QStringLiteral("Found locally; host verification has not completed yet.")},
        {QStringLiteral("host_validated"), QStringLiteral("Endpoints and adjacency were validated by the local host verifier.")},
        {QStringLiteral("submitted"), QStringLiteral("Submitted to the configured Gapcoin node; no terminal node result yet.")},
        {QStringLiteral("node_accepted"), QStringLiteral("Accepted by the connected Gapcoin node.")},
        {QStringLiteral("canonical_confirmed"), QStringLiteral("Accepted and later confirmed on the canonical chain.")},
        {QStringLiteral("rejected"), QStringLiteral("Mathematically valid gap whose associated block/share was rejected.")},
        {QStringLiteral("orphaned"), QStringLiteral("Mathematically valid gap from a block that did not remain canonical.")},
        {QStringLiteral("unknown"), QStringLiteral("Preserved result whose network state could not be established.")}};
    for (const auto& proof : proofStates) {
        m_proofFilter->addItem(proof.first, proof.first);
        m_proofFilter->setItemData(m_proofFilter->count() - 1, proof.second, Qt::ToolTipRole);
    }
    filters->addWidget(m_search, 2); filters->addWidget(m_minimumMerit); filters->addWidget(m_proofFilter);
    auto* publicationActions = new QHBoxLayout;
    m_publicationGuidance = new QLabel(catalogue);
    m_publicationGuidance->setObjectName(QStringLiteral("archivePublicationGuidance"));
    m_publicationGuidance->setWordWrap(true);
    m_verifySelected = new QPushButton(QStringLiteral("CHECK SELECTED"), catalogue);
    m_verifyPending = new QPushButton(QStringLiteral("CHECK ALL PENDING"), catalogue);
    m_verifySelected->setObjectName(QStringLiteral("archiveCheckSelected"));
    m_verifyPending->setObjectName(QStringLiteral("archiveCheckAllPending"));
    m_verifySelected->setToolTip(QStringLiteral(
        "Manually compare the checked Prime Gap List review row(s) with the current official snapshot. No automatic polling occurs."));
    m_verifyPending->setToolTip(QStringLiteral(
        "Manually recheck every pending-review or accepted-but-not-published discovery. This is never started automatically."));
    publicationActions->addWidget(m_publicationGuidance, 1);
    publicationActions->addWidget(m_verifySelected);
    publicationActions->addWidget(m_verifyPending);
    auto* evidence = new QSplitter(Qt::Horizontal, catalogue);
    evidence->setChildrenCollapsible(false);
    m_table = new QTableWidget(evidence);
    m_table->setObjectName(QStringLiteral("archiveCatalogueTable"));
    m_table->setColumnCount(9);
    m_table->setHorizontalHeaderLabels({"Select", "UTC", "Merit", "Gap", "Shift", "Proof", "Device", "Prime Gap List", "Discovery ID"});
    m_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_table->setSelectionBehavior(QAbstractItemView::SelectRows);
    m_table->setSelectionMode(QAbstractItemView::ExtendedSelection);
    m_table->verticalHeader()->hide();
    for (int column = 0; column < 8; ++column)
        m_table->horizontalHeader()->setSectionResizeMode(column, QHeaderView::ResizeToContents);
    m_table->horizontalHeader()->setSectionResizeMode(8, QHeaderView::Stretch);
    m_detail = new QPlainTextEdit(evidence);
    m_detail->setReadOnly(true);
    m_detail->setPlaceholderText(QStringLiteral("Select one exact discovery to inspect its full endpoints and custody state."));
    evidence->setStretchFactor(0, 3); evidence->setStretchFactor(1, 2);
    catalogueLayout->addWidget(catalogueTitle);
    catalogueLayout->addLayout(filters);
    catalogueLayout->addLayout(publicationActions);
    catalogueLayout->addWidget(evidence, 1);

    auto* activityCard = new QFrame(this);
    activityCard->setObjectName(QStringLiteral("archiveCard"));
    auto* activityLayout = new QVBoxLayout(activityCard);
    activityLayout->setContentsMargins(18, 14, 18, 16);
    auto* activityTitle = new QLabel(QStringLiteral("IMMUTABLE ACTIVITY · BACKUPS, SEALS, EXPORTS"), activityCard);
    activityTitle->setObjectName(QStringLiteral("archiveCardTitle"));
    m_activity = new QPlainTextEdit(activityCard);
    m_activity->setObjectName(QStringLiteral("archiveActivity"));
    m_activity->setReadOnly(true);
    m_activity->setPlaceholderText(QStringLiteral("No export receipt has been created in this session."));
    activityLayout->addWidget(activityTitle);
    activityLayout->addWidget(m_activity, 1);
    auto* viewNavigation = new QFrame(this);
    viewNavigation->setObjectName(QStringLiteral("archiveViewNavigation"));
    auto* viewNavigationLayout = new QHBoxLayout(viewNavigation);
    viewNavigationLayout->setContentsMargins(7, 7, 7, 7);
    viewNavigationLayout->setSpacing(8);
    auto* viewGroup = new QButtonGroup(viewNavigation);
    viewGroup->setExclusive(true);
    auto* views = new QStackedWidget(this);
    const QStringList viewLabels{
        QStringLiteral("01  DISCOVERY LIBRARY\nSEARCH + INSPECT"),
        QStringLiteral("02  EVIDENCE ROUTE\nQUALIFY + PACKAGE"),
        QStringLiteral("03  AUDIT TRAIL\nBACKUPS + EXPORTS")};
    for (int index = 0; index < viewLabels.size(); ++index) {
        auto* button = new QPushButton(viewLabels.at(index), viewNavigation);
        button->setCheckable(true);
        button->setCursor(Qt::PointingHandCursor);
        viewGroup->addButton(button, index);
        viewNavigationLayout->addWidget(button, 1);
        connect(button, &QPushButton::clicked, views,
                [views, index] { views->setCurrentIndex(index); });
    }
    viewGroup->button(0)->setChecked(true);

    auto* libraryPage = new QWidget(views);
    auto* libraryLayout = new QVBoxLayout(libraryPage);
    libraryLayout->setContentsMargins(0, 0, 0, 0);
    libraryLayout->addWidget(catalogue);
    auto* evidencePage = new QWidget(views);
    auto* evidenceLayout = new QVBoxLayout(evidencePage);
    evidenceLayout->setContentsMargins(0, 0, 0, 0);
    evidenceLayout->addWidget(route);
    evidenceLayout->addStretch(1);
    auto* activityPage = new QWidget(views);
    auto* activityPageLayout = new QVBoxLayout(activityPage);
    activityPageLayout->setContentsMargins(0, 0, 0, 0);
    activityPageLayout->addWidget(activityCard);
    views->addWidget(libraryPage);
    views->addWidget(evidencePage);
    views->addWidget(activityPage);
    connect(views, &QStackedWidget::currentChanged, viewNavigation,
            [viewGroup](int index) {
        if (auto* button = viewGroup->button(index)) button->setChecked(true);
    });
    root->addWidget(viewNavigation);
    root->addWidget(views, 1);

    setStyleSheet(HorizonWorkspaceControlStyle() + QStringLiteral(
        "QWidget#archiveExportWorkspace{background:#02131a;color:#e8fffb;}"
        "QFrame#archiveHero{background:#031820;border:1px solid #16515c;border-radius:14px;}"
        "QLabel#archiveEyebrow{color:#48c8ed;font:600 9px monospace;}"
        "QLabel#archiveTitle{color:#69efc5;font:700 22px monospace;}"
        "QLabel#archiveSubtitle,QLabel#archiveHint{color:#83b9c4;font:9px monospace;}"
        "QLabel#archivePublicationGuidance{color:#ffca72;font:700 9px monospace;padding:5px 2px;}"
        "QLabel#archiveMetric{background:#062832;border:1px solid #24606d;border-radius:10px;"
        "padding:9px;color:#dffff8;font:700 10px monospace;}"
        "QFrame#archiveCard{background:#041b23;border:1px solid #174b56;border-radius:14px;}"
        "QLabel#archiveCardTitle{color:#ffad4a;font:700 10px monospace;}"
        "QFrame#archiveFlow{background:#031820;border:1px solid #174b56;border-radius:12px;}"
        "QLabel#archiveFlowStep{background:#062832;border:1px solid #24606d;border-radius:9px;"
        "padding:8px;color:#b9e8df;font:700 9px monospace;}"
        "QFrame#archiveViewNavigation{background:#031820;border:1px solid #174b56;border-radius:12px;}"
        "QFrame#archiveViewNavigation QPushButton{background:#041b23;color:#78b9c6;"
        "border:1px solid #174b56;border-radius:10px;text-align:left;padding:7px 14px;}"
        "QFrame#archiveViewNavigation QPushButton:checked{background:#0a3535;color:#69efc5;"
        "border-color:#69efc5;border-left:4px solid #ffad4a;}"
        "QTableWidget{padding:0;}"
        "QTableWidget::indicator{width:14px;height:14px;border:1px solid #4b8792;"
        "background:#031820;border-radius:3px;}"
        "QTableWidget::indicator:checked{background:#69efc5;border-color:#69efc5;}"));

    connect(m_record, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this] { invalidateGeneratedBundle(); refresh(); });
    connect(m_generate, &QPushButton::clicked, this, [this] {
        QString error;
        if (!generateSelectedBundle(&error)) {
            m_bundlePreview->setPlainText(QStringLiteral("BUNDLE NOT GENERATED · %1").arg(error));
        }
        refresh();
    });
    connect(m_copy, &QPushButton::clicked, this, [this] {
        if (!m_generatedBundle.isEmpty())
            QApplication::clipboard()->setText(QString::fromUtf8(m_generatedBundle));
    });
    connect(m_export, &QPushButton::clicked, this, [this] { chooseExportPath(); });
    connect(m_search, &QLineEdit::textChanged, this, [this] { rebuildCatalogue(); });
    connect(m_minimumMerit, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
            [this] { rebuildCatalogue(); });
    connect(m_proofFilter, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this] { rebuildCatalogue(); });
    connect(m_table, &QTableWidget::itemSelectionChanged, this,
            [this] { showCatalogueSelection(); refreshPublicationControls(); });
    connect(m_table, &QTableWidget::itemChanged, this,
            [this](QTableWidgetItem* item) {
                if (item && item->column() == 0) refreshPublicationControls();
            });
    connect(m_verifySelected, &QPushButton::clicked, this, [this] {
        QString error;
        if (!verifyPublicationNow(selectedPublicationHistoryIds(), &error))
            QMessageBox::warning(this, QStringLiteral("Publication check not completed"), error);
    });
    connect(m_verifyPending, &QPushButton::clicked, this, [this] {
        QString error;
        if (!verifyPublicationNow(pendingPublicationHistoryIds(), &error))
            QMessageBox::warning(this, QStringLiteral("Publication check not completed"), error);
    });
    refresh();
}

void ArchiveExportWorkspace::setJournalPath(const QString& path)
{
    m_journalPath = path;
    loadJournal();
}

void ArchiveExportWorkspace::setReceiptDirectory(const QString& path)
{
    m_receiptDirectory = path;
    loadReceipts();
    loadPublicationReceipts();
    backfillAutomaticRecordBackups();
    refresh();
}

void ArchiveExportWorkspace::setPrimeGapListSnapshotPath(const QString& path)
{
    m_primeGapListSnapshotPath = path;
    refreshPublicationControls();
}

void ArchiveExportWorkspace::setDiscovererInput(const QString& userName)
{
    m_discovererInput = userName;
    invalidateGeneratedBundle();
    refresh();
}

QString ArchiveExportWorkspace::discovererName() const
{
    return HorizonDiscovererName(m_discovererInput);
}

void ArchiveExportWorkspace::loadJournal()
{
    invalidateGeneratedBundle();
    m_records.clear();
    QFile file(m_journalPath);
    if (file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        while (!file.atEnd()) {
            GapScienceRecord record;
            QString error;
            if (ParseExactGapV1(file.readLine(), &record, &error)) m_records.push_back(record);
        }
    }
    rebuildRecordChoices();
}

void ArchiveExportWorkspace::loadReceipts()
{
    m_receipts.clear();
    m_automaticBackupReceiptPaths.clear();
    const QDir directory(m_receiptDirectory);
    if (!directory.exists()) return;
    const QFileInfoList files = directory.entryInfoList(
        {QStringLiteral("*.json")}, QDir::Files, QDir::Name);
    for (const QFileInfo& info : files) {
        QFile file(info.absoluteFilePath());
        if (!file.open(QIODevice::ReadOnly)) continue;
        QJsonParseError parseError{};
        const QJsonDocument document = QJsonDocument::fromJson(file.readAll(), &parseError);
        if (parseError.error != QJsonParseError::NoError || !document.isObject()) continue;
        const QJsonObject object = document.object();
        const QString schema = object.value(QStringLiteral("schema")).toString();
        if (schema != QLatin1String("gapminer-horizon-export-receipt-v1") &&
            schema != QLatin1String("gapminer-horizon-export-receipt-v2")) continue;
        HorizonExportReceipt receipt;
        receipt.receiptId = object.value(QStringLiteral("receipt_id")).toString();
        receipt.createdUtc = object.value(QStringLiteral("created_utc")).toString();
        receipt.historyId = object.value(QStringLiteral("history_id")).toString();
        receipt.discoverer = object.value(QStringLiteral("discoverer")).toString();
        receipt.artifactPath = object.value(QStringLiteral("artifact_path")).toString();
        receipt.artifactSha256 = object.value(QStringLiteral("artifact_sha256")).toString();
        receipt.sourceJournalSha256 = object.value(
            QStringLiteral("source_journal_sha256")).toString();
        receipt.operation = object.value(QStringLiteral("operation")).toString(
            QStringLiteral("EXPORT_ONE_DISCOVERY"));
        receipt.artifactBytes = qint64(object.value(
            QStringLiteral("artifact_bytes")).toDouble(0));
        receipt.recordCount = object.value(QStringLiteral("record_count")).toInt(1);
        receipt.status = object.value(QStringLiteral("status")).toString();
        if (receipt.receiptId.isEmpty() || receipt.historyId.isEmpty() ||
            receipt.artifactSha256.size() != 64) continue;
        const QFileInfo artifact(receipt.artifactPath);
        if (!artifact.isFile()) receipt.status = QStringLiteral("MISSING ARTIFACT");
        else if (sha256File(receipt.artifactPath).compare(
                     receipt.artifactSha256, Qt::CaseInsensitive) != 0)
            receipt.status = QStringLiteral("HASH MISMATCH");
        else receipt.status += QStringLiteral(" · VERIFIED ON DISK");
        if (receipt.operation == QLatin1String("AUTO_BACKUP_ONE")) {
            m_automaticBackupReceiptPaths.insert(
                QFileInfo(receipt.artifactPath).absoluteFilePath());
        }
        m_receipts.push_back(std::move(receipt));
    }
    std::sort(m_receipts.begin(), m_receipts.end(), [](const auto& left, const auto& right) {
        return left.createdUtc < right.createdUtc;
    });
}

void ArchiveExportWorkspace::loadPublicationReceipts()
{
    m_publicationReceipts.clear();
    m_latestPublication.clear();
    const QDir directory(QDir(m_receiptDirectory).filePath(
        QStringLiteral("publication-status")));
    if (!directory.exists()) return;
    const QFileInfoList files = directory.entryInfoList(
        {QStringLiteral("*.json")}, QDir::Files, QDir::Name);
    for (const QFileInfo& info : files) {
        QFile file(info.absoluteFilePath());
        if (!file.open(QIODevice::ReadOnly)) continue;
        QJsonParseError parseError{};
        const QJsonDocument document = QJsonDocument::fromJson(file.readAll(), &parseError);
        if (parseError.error != QJsonParseError::NoError || !document.isObject()) continue;
        const QJsonObject object = document.object();
        if (object.value(QStringLiteral("schema")).toString() !=
            QLatin1String("gapminer-horizon-publication-status-v1")) continue;
        HorizonPublicationReceipt receipt;
        receipt.receiptId = object.value(QStringLiteral("receipt_id")).toString();
        receipt.createdUtc = object.value(QStringLiteral("created_utc")).toString();
        receipt.historyId = object.value(QStringLiteral("history_id")).toString();
        receipt.status = canonicalPublicationStatus(
            object.value(QStringLiteral("status")).toString());
        receipt.evidence = object.value(QStringLiteral("evidence")).toString();
        receipt.sourceSha256 = object.value(QStringLiteral("source_sha256")).toString();
        if (receipt.receiptId.isEmpty() || receipt.historyId.isEmpty() ||
            receipt.status.isEmpty() || receipt.evidence.isEmpty()) continue;
        m_publicationReceipts.push_back(std::move(receipt));
    }
    std::sort(m_publicationReceipts.begin(), m_publicationReceipts.end(),
              [](const auto& left, const auto& right) {
        if (left.createdUtc != right.createdUtc) return left.createdUtc < right.createdUtc;
        return left.receiptId < right.receiptId;
    });
    for (const auto& receipt : m_publicationReceipts)
        m_latestPublication.insert(receipt.historyId, receipt);
}

void ArchiveExportWorkspace::backfillAutomaticRecordBackups()
{
    if (m_receiptDirectory.isEmpty() || m_journalPath.isEmpty()) return;
    // Every receipt created by this pass is bound to the same journal
    // snapshot.  Re-hashing the complete append-only journal for each record
    // made first launch quadratic in the corpus size.
    const QString sourceJournalSha256 = sha256File(m_journalPath);
    QFile journal(m_journalPath);
    if (!journal.open(QIODevice::ReadOnly | QIODevice::Text)) return;
    while (!journal.atEnd()) {
        const QByteArray line = journal.readLine();
        GapScienceRecord record;
        QString parseError;
        if (!ParseExactGapV1(line, &record, &parseError)) continue;
        QString backupError;
        if (!persistAutomaticRecord(line, record, sourceJournalSha256,
                                    &backupError)) {
            m_activity->appendPlainText(QStringLiteral(
                "AUTO BACKUP FAILED · %1 · %2").arg(record.id, backupError));
        }
    }
}

bool ArchiveExportWorkspace::persistAutomaticRecord(const QByteArray& sourceLine,
                                                     const GapScienceRecord& record,
                                                     QString* error)
{
    return persistAutomaticRecord(sourceLine, record, sha256File(m_journalPath), error);
}

bool ArchiveExportWorkspace::persistAutomaticRecord(const QByteArray& sourceLine,
                                                     const GapScienceRecord& record,
                                                     const QString& sourceJournalSha256,
                                                     QString* error)
{
    if (m_receiptDirectory.isEmpty()) {
        if (error) *error = QStringLiteral("RECEIPT DIRECTORY IS NOT CONFIGURED");
        return false;
    }
    QByteArray bytes = sourceLine.trimmed();
    bytes.append('\n');
    const QString directory = QDir(m_receiptDirectory).filePath(
        QStringLiteral("automatic-records"));
    if (!QDir().mkpath(directory)) {
        if (error) *error = QStringLiteral("CANNOT CREATE AUTOMATIC BACKUP DIRECTORY");
        return false;
    }
    const QString path = QDir(directory).filePath(record.id + QStringLiteral(".jsonl"));
    if (QFileInfo::exists(path)) {
        QFile existing(path);
        if (!existing.open(QIODevice::ReadOnly) || existing.readAll() != bytes) {
            if (error) *error = QStringLiteral("EXISTING AUTOMATIC BACKUP DOES NOT MATCH");
            return false;
        }
    } else if (!atomicCreateOnly(path, bytes, error)) return false;
    const QString absolutePath = QFileInfo(path).absoluteFilePath();
    if (m_automaticBackupReceiptPaths.contains(absolutePath)) return true;
    HorizonExportReceipt receipt;
    receipt.receiptId = QUuid::createUuid().toString(QUuid::WithoutBraces);
    receipt.createdUtc = QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs);
    receipt.historyId = record.id;
    receipt.discoverer = discovererName();
    receipt.artifactPath = absolutePath;
    receipt.artifactSha256 = QString::fromLatin1(
        QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
    receipt.sourceJournalSha256 = sourceJournalSha256;
    receipt.operation = QStringLiteral("AUTO_BACKUP_ONE");
    receipt.artifactBytes = bytes.size();
    receipt.recordCount = 1;
    receipt.status = QStringLiteral("DURABLE DISCOVERY · LOCAL ONLY");
    if (!persistReceipt(receipt, error)) return false;
    m_receipts.push_back(receipt);
    m_automaticBackupReceiptPaths.insert(absolutePath);
    return true;
}

int ArchiveExportWorkspace::automaticBackupCount() const
{
    return int(std::count_if(m_receipts.cbegin(), m_receipts.cend(), [](const auto& receipt) {
        return receipt.operation == QLatin1String("AUTO_BACKUP_ONE");
    }));
}

int ArchiveExportWorkspace::receiptIntegrityFailureCount() const
{
    return int(std::count_if(m_receipts.cbegin(), m_receipts.cend(), [](const auto& receipt) {
        return receipt.status == QLatin1String("MISSING ARTIFACT") ||
               receipt.status == QLatin1String("HASH MISMATCH");
    }));
}

QString ArchiveExportWorkspace::publicationStatus(const QString& historyId) const
{
    const auto it = m_latestPublication.constFind(historyId);
    return it == m_latestPublication.cend() ? QString{} : it->status;
}

int ArchiveExportWorkspace::pendingPublicationCount() const
{
    int count = 0;
    for (auto it = m_latestPublication.cbegin(); it != m_latestPublication.cend(); ++it)
        if (publicationCanBeChecked(it->status)) ++count;
    return count;
}

bool ArchiveExportWorkspace::recordPublicationStatus(const QString& historyId,
                                                      const QString& status,
                                                      const QString& evidence,
                                                      QString* error)
{
    const bool known = std::any_of(m_records.cbegin(), m_records.cend(),
                                   [&historyId](const auto& record) {
        return record.id.compare(historyId, Qt::CaseInsensitive) == 0;
    });
    if (!known) {
        if (error) *error = QStringLiteral("PRIME GAP LIST STATUS REFERENCES AN UNKNOWN DISCOVERY");
        return false;
    }
    const QString canonical = canonicalPublicationStatus(status);
    if (canonical.isEmpty()) {
        if (error) *error = QStringLiteral("UNKNOWN PRIME GAP LIST STATUS");
        return false;
    }
    const QString proof = evidence.trimmed();
    if (proof.isEmpty() || proof.size() > 4096) {
        if (error) *error = QStringLiteral("PRIME GAP LIST STATUS REQUIRES BOUNDED NON-EMPTY EVIDENCE");
        return false;
    }
    const QString previous = publicationStatus(historyId);
    if (!publicationTransitionAllowed(previous, canonical)) {
        if (error) *error = QStringLiteral("REFUSING INVALID PRIME GAP LIST STATE TRANSITION %1 -> %2")
                                .arg(previous.isEmpty() ? QStringLiteral("NO PGL EVIDENCE") : previous,
                                     canonical);
        return false;
    }
    HorizonPublicationReceipt receipt;
    receipt.receiptId = QUuid::createUuid().toString(QUuid::WithoutBraces);
    receipt.createdUtc = QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs);
    receipt.historyId = historyId;
    receipt.status = canonical;
    receipt.evidence = proof;
    static const QRegularExpression hashPattern(QStringLiteral("\\b[0-9a-fA-F]{64}\\b"));
    const auto hashMatch = hashPattern.match(proof);
    if (hashMatch.hasMatch()) receipt.sourceSha256 = hashMatch.captured().toLower();
    if (!persistPublicationReceipt(receipt, error)) return false;
    m_publicationReceipts.push_back(receipt);
    m_latestPublication.insert(receipt.historyId, receipt);
    rebuildCatalogue();
    refresh();
    return true;
}

bool ArchiveExportWorkspace::verifyPublicationNow(const QStringList& historyIds,
                                                   QString* error)
{
    QStringList uniqueIds;
    for (const QString& id : historyIds)
        if (!id.isEmpty() && !uniqueIds.contains(id)) uniqueIds.push_back(id);
    if (uniqueIds.isEmpty()) {
        if (error) *error = QStringLiteral("SELECT AT LEAST ONE PENDING REVIEW OR ACCEPTED PRIME GAP LIST DISCOVERY");
        return false;
    }
    QFile snapshot(m_primeGapListSnapshotPath);
    if (!snapshot.open(QIODevice::ReadOnly | QIODevice::Text)) {
        if (error) *error = QStringLiteral(
            "OFFICIAL PRIME GAP LIST SNAPSHOT IS UNAVAILABLE · SYNC IT IN GAP SCIENCE FIRST");
        return false;
    }
    PrimeGapListCatalog catalog;
    const PrimeGapListParseReport report = catalog.ingestSql(&snapshot);
    snapshot.close();
    if (report.accepted <= 0 || report.oversized > 0) {
        if (error) *error = QStringLiteral("PRIME GAP LIST SNAPSHOT FAILED BOUNDED VALIDATION");
        return false;
    }
    const QString snapshotHash = sha256File(m_primeGapListSnapshotPath);
    if (snapshotHash.size() != 64) {
        if (error) *error = QStringLiteral("CANNOT HASH PRIME GAP LIST SNAPSHOT");
        return false;
    }
    struct Decision { QString id; QString status; QString evidence; };
    QVector<Decision> decisions;
    for (const QString& id : uniqueIds) {
        const auto recordIt = std::find_if(m_records.cbegin(), m_records.cend(),
                                           [&id](const auto& record) {
            return record.id.compare(id, Qt::CaseInsensitive) == 0;
        });
        if (recordIt == m_records.cend() ||
            !publicationCanBeChecked(publicationStatus(recordIt->id))) {
            if (error) *error = QStringLiteral(
                "ONLY PENDING REVIEW OR ACCEPTED-BUT-NOT-PUBLISHED DISCOVERIES CAN BE CHECKED");
            return false;
        }
        const bool listed = std::any_of(catalog.entries().cbegin(), catalog.entries().cend(),
                                        [&recordIt](const auto& entry) {
            return entry.gapSize == recordIt->gap &&
                   entry.startPrime == recordIt->leftEndpoint;
        });
        const QString next = listed ? QStringLiteral("PUBLISHED")
                                    : publicationStatus(recordIt->id);
        const QString result = listed
            ? QStringLiteral("OFFICIAL PRIME GAP LIST SNAPSHOT %1 · EXACT START/GAP MATCH")
                  .arg(snapshotHash)
            : QStringLiteral("OFFICIAL PRIME GAP LIST SNAPSHOT %1 · NOT PUBLISHED AT MANUAL CHECK · RECHECK REQUIRED")
                  .arg(snapshotHash);
        decisions.push_back({recordIt->id, next, result});
    }
    for (const Decision& decision : decisions) {
        if (!recordPublicationStatus(decision.id, decision.status,
                                     decision.evidence, error)) return false;
    }
    if (error) error->clear();
    return true;
}

bool ArchiveExportWorkspace::admitDurableJournalLine(const QByteArray& line, QString* error)
{
    GapScienceRecord record;
    if (!ParseExactGapV1(line, &record, error)) return false;
    const bool alreadyVisible = std::any_of(
        m_records.cbegin(), m_records.cend(), [&](const auto& existing) {
            return existing.id.compare(record.id, Qt::CaseInsensitive) == 0;
        });
    QString backupError;
    const bool backupOk = persistAutomaticRecord(line, record, &backupError);
    if (!alreadyVisible) {
        m_records.push_back(record);
        rebuildRecordChoices();
    }
    if (!backupOk) {
        const QString warning = QStringLiteral("AUTO BACKUP FAILED · %1 · %2")
                                    .arg(record.id, backupError);
        m_activity->appendPlainText(warning);
        if (error) *error = warning;
    } else if (error) {
        error->clear();
    }
    // The caller only invokes this method after the canonical journal line
    // has crossed its durable-write boundary.  A secondary backup failure is
    // visible and retryable, but must never hide or discard that source record.
    return true;
}

void ArchiveExportWorkspace::rebuildRecordChoices()
{
    const QString selectedId = m_record->currentData().toString();
    m_record->clear();
    std::sort(m_records.begin(), m_records.end(), [](const auto& left, const auto& right) {
        return left.discoveredUtc > right.discoveredUtc;
    });
    for (const auto& record : m_records) {
        m_record->addItem(QStringLiteral("M%1 · Δ%2 · %3")
                              .arg(record.merit, 0, 'f', 6).arg(record.gap)
                              .arg(record.discoveredUtc.toLocalTime().toString("yyyy-MM-dd HH:mm")),
                          record.id);
    }
    const int restored = m_record->findData(selectedId);
    if (restored >= 0) m_record->setCurrentIndex(restored);
    rebuildCatalogue();
    refresh();
}

void ArchiveExportWorkspace::rebuildCatalogue()
{
    if (!m_table) return;
    QSet<QString> checkedIds;
    for (int row = 0; row < m_table->rowCount(); ++row) {
        auto* check = m_table->item(row, 0);
        if (check && check->checkState() == Qt::Checked)
            checkedIds.insert(check->data(Qt::UserRole + 1).toString());
    }
    m_visibleIndexes.clear();
    const QString needle = m_search->text().trimmed();
    const double minimum = m_minimumMerit->value();
    const QString proof = m_proofFilter->currentData().toString();
    for (int index = 0; index < m_records.size(); ++index) {
        const auto& record = m_records.at(index);
        const bool textMatch = needle.isEmpty() || record.id.contains(needle, Qt::CaseInsensitive) ||
            record.runId.contains(needle, Qt::CaseInsensitive) ||
            record.device.contains(needle, Qt::CaseInsensitive) ||
            record.leftEndpoint.contains(needle) || record.rightEndpoint.contains(needle);
        if (textMatch && record.merit >= minimum &&
            (proof.isEmpty() || record.proofStatus == proof)) m_visibleIndexes.push_back(index);
    }
    m_table->setRowCount(m_visibleIndexes.size());
    for (int row = 0; row < m_visibleIndexes.size(); ++row) {
        const int index = m_visibleIndexes.at(row);
        const auto& record = m_records.at(index);
        const QString publication = publicationStatus(record.id);
        const QStringList values{QString{},
            record.discoveredUtc.toLocalTime().toString("yyyy-MM-dd HH:mm:ss"),
            QString::number(record.merit, 'f', 6), QString::number(record.gap),
            QString::number(record.shift), record.proofStatus,
            friendlyDeviceName(record.device),
            HorizonPublicationDisplayStatus(publication), record.id};
        for (int column = 0; column < values.size(); ++column) {
            auto* item = new QTableWidgetItem(values.at(column));
            if (column == 0) {
                item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
                item->setCheckState(checkedIds.contains(record.id) ? Qt::Checked : Qt::Unchecked);
                item->setData(Qt::UserRole, index);
                item->setData(Qt::UserRole + 1, record.id);
                item->setToolTip(QStringLiteral("Check this discovery to include it in CHECK SELECTED."));
                item->setText(QStringLiteral("✓"));
                item->setTextAlignment(Qt::AlignCenter);
            }
            if (column == 6) item->setToolTip(record.device);
            if (column == 7) {
                const auto state = m_latestPublication.constFind(record.id);
                item->setToolTip(state == m_latestPublication.cend()
                    ? HorizonPublicationActionGuidance(QString{},
                          QFileInfo::exists(m_primeGapListSnapshotPath))
                    : QStringLiteral("%1\n\nLAST EVIDENCE\n%2")
                          .arg(HorizonPublicationActionGuidance(state->status,
                                   QFileInfo::exists(m_primeGapListSnapshotPath)),
                               state->evidence));
            }
            m_table->setItem(row, column, item);
        }
    }
    if (m_table->rowCount() == 0 || m_table->selectedItems().isEmpty()) m_detail->clear();
    refreshPublicationControls();
}

void ArchiveExportWorkspace::showCatalogueSelection()
{
    const int row = m_table->currentRow();
    if (row < 0 || row >= m_visibleIndexes.size()) { m_detail->clear(); return; }
    const int index = m_visibleIndexes.at(row);
    const auto& record = m_records.at(index);
    const int routeIndex = m_record->findData(record.id);
    if (routeIndex >= 0) m_record->setCurrentIndex(routeIndex);
    const QString publication = publicationStatus(record.id);
    m_detail->setPlainText(QStringLiteral(
        "EXACT LOCAL DISCOVERY\n\nUTC          %1\nMERIT        %2\nGAP          %3\nSHIFT        %4\nNETWORK PROOF %5\nCERTIFICATE  %6\nDEVICE       %7\nRUN          %8\nHEIGHT       %9\nBLOCK HASH   %10\nPRIME GAP LIST %11\nACTION       %12\n\nLEFT PRIME   %13\n\nRIGHT PRIME  %14\n\nDISCOVERY ID %15")
        .arg(record.discoveredUtc.toUTC().toString(Qt::ISODateWithMs))
        .arg(record.merit, 0, 'f', 9).arg(record.gap).arg(record.shift)
        .arg(record.proofStatus, record.certificateKind, record.device, record.runId)
        .arg(record.height < 0 ? QStringLiteral("—") : QString::number(record.height))
        .arg(record.blockHash.isEmpty() ? QStringLiteral("—") : record.blockHash)
        .arg(HorizonPublicationDisplayStatus(publication))
        .arg(HorizonPublicationActionGuidance(publication,
             QFileInfo::exists(m_primeGapListSnapshotPath)))
        .arg(record.leftEndpoint, record.rightEndpoint, record.id));
}

QStringList ArchiveExportWorkspace::selectedPublicationHistoryIds() const
{
    QStringList ids;
    if (!m_table) return ids;
    for (int row = 0; row < m_table->rowCount(); ++row) {
        const QTableWidgetItem* check = m_table->item(row, 0);
        if (!check || check->checkState() != Qt::Checked) continue;
        const int recordIndex = check->data(Qt::UserRole).toInt();
        if (recordIndex < 0 || recordIndex >= m_records.size()) continue;
        const QString id = m_records.at(recordIndex).id;
        if (publicationCanBeChecked(publicationStatus(id)) && !ids.contains(id))
            ids.push_back(id);
    }
    return ids;
}

QStringList ArchiveExportWorkspace::pendingPublicationHistoryIds() const
{
    QStringList ids;
    for (const auto& record : m_records)
        if (publicationCanBeChecked(publicationStatus(record.id))) ids.push_back(record.id);
    return ids;
}

void ArchiveExportWorkspace::refreshPublicationControls()
{
    if (!m_publicationGuidance || !m_verifySelected || !m_verifyPending) return;
    const bool snapshotAvailable = QFileInfo::exists(m_primeGapListSnapshotPath);
    const QStringList selected = selectedPublicationHistoryIds();
    const QStringList pending = pendingPublicationHistoryIds();
    QString status;
    if (m_table && m_table->currentRow() >= 0 &&
        m_table->currentRow() < m_visibleIndexes.size()) {
        status = publicationStatus(m_records.at(
            m_visibleIndexes.at(m_table->currentRow())).id);
    } else {
        const int index = selectedRecordIndex();
        if (index >= 0 && index < m_records.size()) status = publicationStatus(m_records.at(index).id);
    }
    QString guidance = HorizonPublicationActionGuidance(status, snapshotAvailable);
    if (selected.size() > 1)
        guidance = QStringLiteral("%1 CHECKABLE ROWS SELECTED · Manual check only; no automatic polling.")
                       .arg(selected.size());
    m_publicationGuidance->setText(guidance);
    m_verifySelected->setEnabled(snapshotAvailable && !selected.isEmpty());
    m_verifyPending->setEnabled(snapshotAvailable && !pending.isEmpty());
    m_verifyPending->setText(QStringLiteral("CHECK ALL PENDING (%1)").arg(pending.size()));
}

int ArchiveExportWorkspace::selectedRecordIndex() const
{
    if (!m_record) return -1;
    const QString historyId = m_record->currentData().toString();
    for (int index = 0; index < m_records.size(); ++index) {
        if (m_records.at(index).id == historyId) return index;
    }
    return -1;
}

bool ArchiveExportWorkspace::buildSelectedBundle(QByteArray& bytes,
                                                 QString& historyId,
                                                 QString& discoverer,
                                                 QString* error) const
{
    const int index = selectedRecordIndex();
    if (index < 0 || index >= m_records.size()) {
        if (error) *error = QStringLiteral("SELECT EXACTLY ONE DURABLE GAP");
        return false;
    }
    QString identityError;
    discoverer = HorizonDiscovererName(m_discovererInput, &identityError);
    if (discoverer.isEmpty()) {
        if (error) *error = identityError;
        return false;
    }
    const GapScienceRecord& record = m_records.at(index);
    const QJsonObject exactRecord = recordJson(record);
    const QByteArray recordBytes = QJsonDocument(exactRecord).toJson(QJsonDocument::Compact);
    const QString recordHash = QString::fromLatin1(
        QCryptographicHash::hash(recordBytes, QCryptographicHash::Sha256).toHex());
    historyId = record.id;
    const QJsonObject bundle{{"schema", "gapminer-horizon-evidence-bundle-v2"},
                             {"created_utc", QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs)},
                             {"discoverer", discoverer},
                             {"discovery_sha256", recordHash},
                             {"prime_gap_list_action", "NOT_PERFORMED"},
                             {"discovery", exactRecord}};
    bytes = QJsonDocument(bundle).toJson(QJsonDocument::Indented);
    return true;
}

bool ArchiveExportWorkspace::generateSelectedBundle(QString* error)
{
    QByteArray bytes;
    QString historyId;
    QString discoverer;
    if (!buildSelectedBundle(bytes, historyId, discoverer, error)) return false;
    m_generatedBundle = bytes;
    m_generatedHistoryId = historyId;
    if (m_bundlePreview) m_bundlePreview->setPlainText(QString::fromUtf8(bytes));
    return true;
}

void ArchiveExportWorkspace::invalidateGeneratedBundle()
{
    m_generatedBundle.clear();
    m_generatedHistoryId.clear();
    if (m_bundlePreview) m_bundlePreview->clear();
}

void ArchiveExportWorkspace::refresh()
{
    QString identityError;
    const QString identity = HorizonDiscovererName(m_discovererInput, &identityError);
    m_custody->setText(QStringLiteral("DURABLE EXACT GAPS\n%1").arg(m_records.size()));
    m_identity->setText(identity.isEmpty()
        ? QStringLiteral("DISCOVERER\nINVALID")
        : QStringLiteral("DISCOVERER\n%1").arg(identity));
    const int listedCount = int(std::count_if(
        m_latestPublication.cbegin(), m_latestPublication.cend(),
        [](const auto& receipt) { return receipt.status == QLatin1String("PUBLISHED"); }));
    m_lastSeal->setText(QStringLiteral("PRIME GAP LIST TRACKER\n%1 review queue · %2 published")
                            .arg(pendingPublicationCount()).arg(listedCount));
    const int index = selectedRecordIndex();
    if (index < 0 || index >= m_records.size()) {
        m_selectedSummary->setText(QStringLiteral("No exact gap is available in the durable journal."));
    } else {
        const auto& record = m_records.at(index);
        m_selectedSummary->setText(QStringLiteral(
            "ONE-DISCOVERY GATE · %1 digits · %2 · network state %3 · Prime Gap List action NOT PERFORMED")
            .arg(record.leftEndpoint.size()).arg(record.epistemicStatus, record.proofStatus));
    }
    const bool selectionReady = index >= 0 && index < m_records.size() && !identity.isEmpty();
    const bool generated = selectionReady && !m_generatedBundle.isEmpty() &&
        m_generatedHistoryId == m_records.at(index).id;
    m_generate->setEnabled(selectionReady);
    m_copy->setEnabled(generated);
    m_export->setEnabled(generated);
    refreshPublicationControls();
    QStringList transcript;
    for (auto it = m_publicationReceipts.crbegin();
         it != m_publicationReceipts.crend(); ++it) {
        transcript << QStringLiteral("%1  PRIME GAP LIST CHECK · %2\n  DISCOVERY %3\n  %4")
                          .arg(it->createdUtc,
                               HorizonPublicationDisplayStatus(it->status),
                               it->historyId, it->evidence);
    }
    for (auto it = m_receipts.crbegin(); it != m_receipts.crend(); ++it) {
        transcript << QStringLiteral("%1  %2  ·  %3\n  GAP %4 · %5 bytes\n  SHA256 %6\n  %7")
                          .arg(it->createdUtc, it->operation, it->status,
                               it->historyId).arg(it->artifactBytes)
                          .arg(it->artifactSha256, it->artifactPath);
    }
    m_activity->setPlainText(transcript.join(QStringLiteral("\n\n")));
}

bool ArchiveExportWorkspace::exportSelectedCreateOnly(const QString& path, QString* error)
{
    const int index = selectedRecordIndex();
    if (index < 0 || index >= m_records.size()) {
        if (error) *error = QStringLiteral("SELECT EXACTLY ONE DURABLE GAP");
        return false;
    }
    const GapScienceRecord& record = m_records.at(index);
    QByteArray bytes = m_generatedHistoryId == record.id ? m_generatedBundle : QByteArray{};
    QString historyId = record.id;
    QString identity;
    if (bytes.isEmpty() && !buildSelectedBundle(bytes, historyId, identity, error)) return false;
    if (identity.isEmpty()) {
        const QJsonDocument document = QJsonDocument::fromJson(bytes);
        identity = document.object().value(QStringLiteral("discoverer")).toString();
    }
    const QJsonDocument bundleDocument = QJsonDocument::fromJson(bytes);
    const QString now = bundleDocument.object().value(QStringLiteral("created_utc")).toString();
    if (!atomicCreateOnly(path, bytes, error)) return false;
    HorizonExportReceipt receipt;
    receipt.receiptId = QUuid::createUuid().toString(QUuid::WithoutBraces);
    receipt.createdUtc = now;
    receipt.historyId = record.id;
    receipt.discoverer = identity;
    receipt.artifactPath = QFileInfo(path).absoluteFilePath();
    receipt.artifactSha256 = QString::fromLatin1(
        QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
    receipt.sourceJournalSha256 = sha256File(m_journalPath);
    receipt.operation = QStringLiteral("EXPORT_ONE_DISCOVERY");
    receipt.artifactBytes = bytes.size();
    receipt.recordCount = 1;
    receipt.status = QStringLiteral("BUNDLE CREATED · LOCAL ONLY");
    QString receiptError;
    if (!persistReceipt(receipt, &receiptError)) {
        if (error) *error = QStringLiteral("ARTIFACT CREATED BUT RECEIPT FAILED: %1").arg(receiptError);
        m_receipts.push_back(receipt);
        refresh();
        return false;
    }
    m_receipts.push_back(receipt);
    refresh();
    return true;
}

bool ArchiveExportWorkspace::persistReceipt(const HorizonExportReceipt& receipt, QString* error)
{
    if (m_receiptDirectory.isEmpty()) {
        if (error) *error = QStringLiteral("RECEIPT DIRECTORY IS NOT CONFIGURED");
        return false;
    }
    if (!QDir().mkpath(m_receiptDirectory)) {
        if (error) *error = QStringLiteral("CANNOT CREATE RECEIPT DIRECTORY");
        return false;
    }
    const QJsonObject object{{"schema", "gapminer-horizon-export-receipt-v2"},
                             {"receipt_id", receipt.receiptId},
                             {"created_utc", receipt.createdUtc},
                             {"history_id", receipt.historyId},
                             {"discoverer", receipt.discoverer},
                             {"artifact_path", receipt.artifactPath},
                             {"artifact_sha256", receipt.artifactSha256},
                             {"source_journal_sha256", receipt.sourceJournalSha256},
                             {"operation", receipt.operation},
                             {"artifact_bytes", double(receipt.artifactBytes)},
                             {"record_count", receipt.recordCount},
                             {"status", receipt.status}};
    const QString path = QDir(m_receiptDirectory).filePath(
        QStringLiteral("%1.json").arg(receipt.receiptId));
    return atomicCreateOnly(path, QJsonDocument(object).toJson(QJsonDocument::Indented), error);
}

bool ArchiveExportWorkspace::persistPublicationReceipt(
    const HorizonPublicationReceipt& receipt, QString* error)
{
    if (m_receiptDirectory.isEmpty()) {
        if (error) *error = QStringLiteral("RECEIPT DIRECTORY IS NOT CONFIGURED");
        return false;
    }
    const QString directory = QDir(m_receiptDirectory).filePath(
        QStringLiteral("publication-status"));
    if (!QDir().mkpath(directory)) {
        if (error) *error = QStringLiteral("CANNOT CREATE PRIME GAP LIST STATUS DIRECTORY");
        return false;
    }
    const QJsonObject object{
        {"schema", "gapminer-horizon-publication-status-v1"},
        {"receipt_id", receipt.receiptId},
        {"created_utc", receipt.createdUtc},
        {"history_id", receipt.historyId},
        {"status", receipt.status},
        {"evidence", receipt.evidence},
        {"source_sha256", receipt.sourceSha256}};
    const QString path = QDir(directory).filePath(
        QStringLiteral("%1-%2.json")
            .arg(receipt.createdUtc).replace(u':', u'-')
            .arg(receipt.receiptId));
    return atomicCreateOnly(path,
        QJsonDocument(object).toJson(QJsonDocument::Indented), error);
}

void ArchiveExportWorkspace::chooseExportPath()
{
    if (m_generatedBundle.isEmpty()) return;
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Create one evidence bundle"), {},
        QStringLiteral("Horizon evidence (*.json)"));
    if (path.isEmpty()) return;
    QString error;
    if (!exportSelectedCreateOnly(path, &error)) {
        QMessageBox::warning(this, QStringLiteral("Export not completed"), error);
    }
}
