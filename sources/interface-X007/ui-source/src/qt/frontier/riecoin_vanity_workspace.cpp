#include "riecoin_vanity_workspace.h"
#include "horizon_workspace_style.h"

#include <QApplication>
#include <QClipboard>
#include <QComboBox>
#include <QCloseEvent>
#include <QFileDialog>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QLocale>
#include <QMessageBox>
#include <QPushButton>
#include <QScrollArea>
#include <QSet>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

using namespace riecoin::vanity;

RiecoinVanityWorkspace::RiecoinVanityWorkspace(QWidget* parent) : QWidget(parent)
{
    setObjectName(QStringLiteral("riecoinVanityWorkspace"));
    setStyleSheet(HorizonWorkspaceControlStyle() + QStringLiteral(
        "QWidget#riecoinVanityContent,QScrollArea{background:#02131a;}"));
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(8, 12, 8, 8);
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    auto* content = new QWidget(scroll);
    content->setObjectName(QStringLiteral("riecoinVanityContent"));
    auto* layout = new QVBoxLayout(content);
    layout->setSpacing(14);
    auto* title = new QLabel(QStringLiteral("RIECOIN VANITY · OWN YOUR ADDRESS"), content);
    title->setStyleSheet(QStringLiteral("color:#69efc5;font:700 16px monospace;"));
    layout->addWidget(title);
    auto* boundary = new QLabel(QStringLiteral(
        "Mainnet ric1p · Bech32m · local CPU or selected NVIDIA GPUs · no wallet or pool changes\n"
        "CPU keys and GPU walk seeds use operating-system secure randomness. GPU memory receives public points only. "
        "Every found key is independently verified with libsecp256k1 and a fresh Schnorr signature before release."), content);
    boundary->setWordWrap(true);
    layout->addWidget(boundary);

    auto* form = new QFormLayout;
    m_backend = new QComboBox(content);
    m_backend->setObjectName(QStringLiteral("vanityBackend"));
    m_backend->addItem(QStringLiteral("CPU · rawtr or tr"),0);
    m_backend->addItem(QStringLiteral("CUDA · one or more NVIDIA GPUs · rawtr only"),1);
    form->addRow(QStringLiteral("Search backend"),m_backend);
    m_type = new QComboBox(content);
    m_type->setObjectName(QStringLiteral("vanityKeyType"));
    m_type->addItem(QStringLiteral("FAST · rawtr · direct output key (Riecoin Core)"), int(KeyType::RawTr));
    m_type->addItem(QStringLiteral("STANDARD · tr · BIP341 no-script tweak"), int(KeyType::Tr));
    m_type->setToolTip(QStringLiteral("Both produce spendable ric1p addresses. Restore the exact descriptor type; rawtr and tr are not interchangeable."));
    form->addRow(QStringLiteral("Key derivation"), m_type);
    m_prefix = new QLineEdit(content);
    m_prefix->setObjectName(QStringLiteral("vanityPrefix"));
    m_prefix->setMaxLength(63);
    m_prefix->setPlaceholderText(QStringLiteral("e.g. cat → ric1pcat… (empty = any)"));
    m_prefix->setToolTip(QStringLiteral("ASCII capitals are visibly converted to lowercase (PttnMe → pttnme). After ric1p, Bech32 excludes b, i, o and 1."));
    form->addRow(QStringLiteral("Prefix after ric1p"), m_prefix);
    m_suffix = new QLineEdit(content);
    m_suffix->setObjectName(QStringLiteral("vanitySuffix"));
    m_suffix->setMaxLength(58);
    m_suffix->setPlaceholderText(QStringLiteral("e.g. ace → …ace (includes the checksum)"));
    m_suffix->setToolTip(QStringLiteral("ASCII capitals are visibly converted to lowercase. Bech32 excludes b, i, o and 1; the suffix includes the address checksum."));
    form->addRow(QStringLiteral("Address suffix"), m_suffix);
    m_threads = new QSpinBox(content);
    m_threads->setObjectName(QStringLiteral("vanityWorkers"));
    m_threads->setRange(1, std::max(1, std::min(32, QThread::idealThreadCount())));
    m_threads->setValue(std::min(2, m_threads->maximum()));
    m_threads->setToolTip(QStringLiteral("Starts only on your request. CPU workers may compete with mining host work; the default is two."));
    form->addRow(QStringLiteral("CPU workers"), m_threads);
    layout->addLayout(form);
    m_gpuControls = new QWidget(content);
    auto* gpuLayout = new QVBoxLayout(m_gpuControls); gpuLayout->setContentsMargins(0,0,0,0);
    m_discover = new QPushButton(QStringLiteral("DETECT NVIDIA GPUs"),m_gpuControls);
    m_discover->setObjectName(QStringLiteral("vanityDiscoverGpus"));
    gpuLayout->addWidget(m_discover);
    m_gpus = new QListWidget(m_gpuControls);
    m_gpus->setObjectName(QStringLiteral("vanityGpus"));
    m_gpus->setMaximumHeight(150); m_gpus->setSelectionMode(QAbstractItemView::NoSelection);
    gpuLayout->addWidget(m_gpus);
    m_gpuStatus = new QLabel(QStringLiteral(
        "Detect devices, then check each GPU to use. No device is selected automatically. "
        "CUDA supports compute capability 7.5+. Device validation runs before each search. "
        "Selected GPUs must be allocated to vanity work: this tool does not stop mining or reserve hardware."),m_gpuControls);
    m_gpuStatus->setWordWrap(true); gpuLayout->addWidget(m_gpuStatus);
    layout->addWidget(m_gpuControls); m_gpuControls->hide();
    m_estimate = new QLabel(content);
    m_estimate->setObjectName(QStringLiteral("vanityPatternStatus"));
    m_estimate->setWordWrap(true);
    layout->addWidget(m_estimate);

    auto* controls = new QHBoxLayout;
    m_start = new QPushButton(QStringLiteral("GENERATE / SEARCH"), content);
    m_start->setObjectName(QStringLiteral("vanityStart"));
    m_stop = new QPushButton(QStringLiteral("STOP"), content);
    m_stop->setObjectName(QStringLiteral("vanityStop"));
    m_stop->setEnabled(false);
    controls->addWidget(m_start); controls->addWidget(m_stop); controls->addStretch();
    layout->addLayout(controls);
    auto* metrics = new QHBoxLayout;
    auto metric = [&](const QString& initial, const QString& name) {
        auto* label = new QLabel(initial, content);
        label->setObjectName(name);
        label->setStyleSheet(QStringLiteral("font:700 13px monospace;color:#e8fffb;background:#041820;border:1px solid #174b56;border-radius:8px;padding:12px;"));
        label->setWordWrap(true);
        metrics->addWidget(label, 1);
        return label;
    };
    m_rate = metric(QStringLiteral("0 addr/s\nWALL-TIME AVERAGE"), QStringLiteral("vanityRate"));
    m_count = metric(QStringLiteral("0\nADDRESS CANDIDATES TESTED"), QStringLiteral("vanityCount"));
    m_elapsed = metric(QStringLiteral("0.0 s\nELAPSED"), QStringLiteral("vanityElapsed"));
    layout->addLayout(metrics);
    m_status = new QLabel(QStringLiteral("READY · no secret is saved automatically"), content);
    m_status->setObjectName(QStringLiteral("vanityStatus"));
    m_status->setWordWrap(true);
    layout->addWidget(m_status);
    m_deviceProgress = new QLabel(content); m_deviceProgress->setWordWrap(true);
    m_deviceProgress->setObjectName(QStringLiteral("vanityGpuProgress"));
    layout->addWidget(m_deviceProgress);

    auto* resultForm = new QFormLayout;
    m_address = new QLineEdit(content);
    m_address->setObjectName(QStringLiteral("vanityPublicAddress"));
    m_address->setReadOnly(true);
    resultForm->addRow(QStringLiteral("Verified public address"), m_address);
    m_descriptor = new QLineEdit(content);
    m_descriptor->setObjectName(QStringLiteral("vanityPublicDescriptor"));
    m_descriptor->setReadOnly(true);
    resultForm->addRow(QStringLiteral("Public descriptor (watch-only)"), m_descriptor);
    layout->addLayout(resultForm);
    auto* backups = new QHBoxLayout;
    m_copy = new QPushButton(QStringLiteral("COPY ADDRESS"), content);
    m_export = new QPushButton(QStringLiteral("EXPORT PRIVATE BACKUP…"), content);
    m_restore = new QPushButton(QStringLiteral("RESTORE / VERIFY BACKUP…"), content);
    m_clear = new QPushButton(QStringLiteral("CLEAR KEY"), content);
    for (auto* button : {m_copy, m_export, m_restore, m_clear}) backups->addWidget(button);
    m_copy->setEnabled(false); m_export->setEnabled(false); m_clear->setEnabled(false);
    layout->addLayout(backups);
    auto* caution = new QLabel(QStringLiteral(
        "Secret records and search buffers use locked, erased memory; keys are never displayed, logged or copied to the clipboard. "
        "Export is a PLAINTEXT, owner-only backup: keep it offline. The file contains a checksummed private "
        "descriptor and explicit Riecoin Core import instructions. Restore here verifies ownership; it does not import into any wallet. "
        "Before sending funds, export, verify the backup and import its exact descriptor in your own Core wallet. "
        "Closing Horizon discards unexported keys. Locked memory does not protect against a compromised computer or crash dumps."), content);
    caution->setWordWrap(true);
    caution->setStyleSheet(QStringLiteral("color:#e8b969;font:10px monospace;"));
    layout->addWidget(caution);
    layout->addStretch();
    scroll->setWidget(content);
    root->addWidget(scroll);

    connect(m_prefix, &QLineEdit::textChanged, this, [this] { validatePattern(); });
    connect(m_suffix, &QLineEdit::textChanged, this, [this] { validatePattern(); });
    connect(m_backend, &QComboBox::currentIndexChanged,this,[this]{updateBackend();});
    connect(m_type, &QComboBox::currentIndexChanged,this,[this]{validatePattern();});
    connect(m_gpus, &QListWidget::itemChanged,this,[this]{validatePattern();});
    connect(m_discover, &QPushButton::clicked,this,[this]{discoverGpus();});
    connect(m_start, &QPushButton::clicked, this, [this] { start(); });
    connect(m_stop, &QPushButton::clicked, this, [this] {
        m_search.cancel(); m_stop->setEnabled(false); m_status->setText(QStringLiteral("STOPPING · waiting for the current finite batch; locked CPU seed/key memory will be erased"));
    });
    connect(m_copy, &QPushButton::clicked, this, [this] { if (m_result) QApplication::clipboard()->setText(m_result->address()); });
    connect(m_export, &QPushButton::clicked, this, [this] { exportBackup(); });
    connect(m_restore, &QPushButton::clicked, this, [this] { restore(); });
    connect(m_clear, &QPushButton::clicked, this, [this] {
        if (mayDiscard()) { showResult({}); m_status->setText(QStringLiteral("KEY CLEARED · locked secret memory erased")); }
    });
    m_timer = new QTimer(this);
    m_timer->setInterval(200);
    connect(m_timer, &QTimer::timeout, this, [this] { refresh(); });
    qApp->installEventFilter(this);
    validatePattern();
}

RiecoinVanityWorkspace::~RiecoinVanityWorkspace() { m_search.cancel(); }

bool RiecoinVanityWorkspace::eventFilter(QObject* watched, QEvent* event)
{
    // The subtab is not a top-level window: guard its containing Horizon window
    // rather than relying on this child receiving closeEvent().
    if (event->type() == QEvent::Close && watched == window() && !mayDiscard()) {
        static_cast<QCloseEvent*>(event)->ignore();
        return true;
    }
    return QWidget::eventFilter(watched, event);
}

void RiecoinVanityWorkspace::validatePattern()
{
    bool normalized=false;
    for(auto* edit:{m_prefix,m_suffix}){
        QString text=edit->text();bool changed=false;
        for(auto& ch:text)if(ch.unicode()>='A'&&ch.unicode()<='Z'){ch=QChar(ch.unicode()+('a'-'A'));changed=true;}
        if(changed){QSignalBlocker block(edit);const int cursor=edit->cursorPosition();edit->setText(text);edit->setCursorPosition(cursor);normalized=true;}
    }
    Pattern pattern;
    QString error;
    m_patternValid = Pattern::compile(m_prefix->text(), m_suffix->text(), pattern, error);
    m_estimate->setText(m_patternValid ? QStringLiteral(
        "VALID · approximately %1 trials on average (%2 constrained bits). "
        "Random search has no guaranteed finish time. ASCII capitals normalize to lowercase; b, i, o and 1 are excluded.")
            .arg(QLocale().toString(std::pow(2.0, pattern.constrainedBits), 'g', 4)).arg(pattern.constrainedBits) : error);
    if(normalized&&m_patternValid)m_estimate->setText(QStringLiteral("CASE NORMALIZED TO LOWERCASE · ")+m_estimate->text());
    m_estimate->setStyleSheet(m_patternValid ? QStringLiteral("color:#78b9c6;") : QStringLiteral("color:#ffad4a;"));
    bool selected=false;
    for(int i=0;i<m_gpus->count();++i)selected|=m_gpus->item(i)->checkState()==Qt::Checked;
    const bool cuda=m_backend->currentData().toInt()==1;
    m_start->setEnabled(m_patternValid && !m_running && !m_discovering &&
        (!cuda || (selected && m_type->currentData().toInt()==int(KeyType::RawTr))));
}

void RiecoinVanityWorkspace::updateBackend()
{
    const bool cuda=m_backend->currentData().toInt()==1;
    if(cuda)m_type->setCurrentIndex(0);
    m_type->setEnabled(!cuda&&!m_running); m_threads->setEnabled(!cuda&&!m_running);
    m_gpuControls->setVisible(cuda); m_gpuControls->setEnabled(!m_running);
    m_discover->setEnabled(!m_running&&!m_discovering);
    validatePattern();
}

void RiecoinVanityWorkspace::discoverGpus()
{
    if(m_running||m_discovering)return;
    m_discovering=true;m_discover->setEnabled(false);
    m_gpuStatus->setText(QStringLiteral("Detecting CUDA devices in the background · no kernels launched"));
    try { m_discovery=std::async(std::launch::async,[]{Discovery r;r.devices=availableCudaDevices(r.error);return r;}); }
    catch (...) { m_discovering=false;m_discover->setEnabled(true);m_gpuStatus->setText(QStringLiteral("Could not start device discovery. CPU mode remains available."));return; }
    m_timer->start();validatePattern();
}

bool RiecoinVanityWorkspace::mayDiscard()
{
    return !m_result || m_backedUp || QMessageBox::warning(this, QStringLiteral("Unexported private key"),
        QStringLiteral("This key has not been exported. Discarding it can permanently lose access to funds sent to this address. Discard it?"),
        QMessageBox::Discard | QMessageBox::Cancel, QMessageBox::Cancel) == QMessageBox::Discard;
}

void RiecoinVanityWorkspace::start()
{
    if (m_running || !mayDiscard()) return;
    QString error;
    const bool cuda=m_backend->currentData().toInt()==1;
    QStringList selected;
    if(cuda){
        if(m_type->currentData().toInt()!=int(KeyType::RawTr))return;
        for(int i=0;i<m_gpus->count();++i)if(m_gpus->item(i)->checkState()==Qt::Checked)selected.push_back(m_gpus->item(i)->data(Qt::UserRole).toString());
        if(selected.empty())return;
        if(QMessageBox::warning(this,QStringLiteral("Start GPU vanity search"),QStringLiteral(
            "Use only GPUs allocated to this search. Vanity work can compete with mining; no miner is stopped or paused automatically. "
            "Continue on the checked GPUs?"),QMessageBox::Yes|QMessageBox::Cancel,QMessageBox::Cancel)!=QMessageBox::Yes)return;
    }
    const bool started=cuda?m_search.startCuda(m_prefix->text(),m_suffix->text(),selected,error):
        m_search.start(m_prefix->text(), m_suffix->text(), KeyType(m_type->currentData().toInt()), m_threads->value(), error);
    if (!started) {
        m_status->setText(error); return;
    }
    showResult({});
    m_running = true;
    m_backend->setEnabled(false);m_gpuControls->setEnabled(false);
    for (QWidget* input : std::array<QWidget*, 5>{m_prefix, m_suffix, m_type, m_threads, m_restore}) input->setEnabled(false);
    m_start->setEnabled(false); m_stop->setEnabled(true);
    m_status->setText(cuda?QStringLiteral("CUDA STARTUP · public-vector checks must pass on every selected GPU before searching"):
        QStringLiteral("SEARCHING · real CPU address candidates · no network or GPU activity"));
    m_timer->start();
    refresh();
}

void RiecoinVanityWorkspace::refresh()
{
    if(m_discovering && m_discovery.wait_for(std::chrono::seconds(0))==std::future_status::ready){
        auto result=m_discovery.get();m_discovering=false;
        QSet<QString> selected;
        for(int i=0;i<m_gpus->count();++i)if(m_gpus->item(i)->checkState()==Qt::Checked)selected.insert(m_gpus->item(i)->data(Qt::UserRole).toString());
        m_gpus->clear();
        for(const auto& gpu:result.devices){
            auto* item=new QListWidgetItem(QStringLiteral("%1 · %2 · CUDA %3.%4").arg(gpu.name,gpu.uuid).arg(gpu.major).arg(gpu.minor),m_gpus);
            item->setFlags(item->flags()|Qt::ItemIsUserCheckable);item->setData(Qt::UserRole,gpu.uuid);
            item->setCheckState(selected.contains(gpu.uuid)?Qt::Checked:Qt::Unchecked);
        }
        m_gpuStatus->setText(result.error.isEmpty()?QStringLiteral(
            "%1 compatible GPUs detected. Check one or more allocated devices; no automatic mining stop or hardware reservation.").arg(result.devices.size()):result.error);
        updateBackend();if(!m_running)m_timer->stop();
    }
    const auto s = m_search.snapshot();
    m_rate->setText(QStringLiteral("%1 addr/s\nWALL-TIME AVERAGE").arg(QLocale().toString(s.addressesPerSecond, 'f', 0)));
    m_count->setText(QStringLiteral("%1\nADDRESS CANDIDATES TESTED").arg(QLocale().toString(qulonglong(s.tested))));
    m_elapsed->setText(QStringLiteral("%1 s\nELAPSED").arg(QLocale().toString(s.elapsedSeconds, 'f', 1)));
    QStringList deviceLines;unsigned verified=0;
    for(const auto& device:s.devices){
        verified+=device.verified;
        deviceLines.push_back(QStringLiteral("%1 · %2 · %3 GPU candidates").arg(device.uuid,
            device.verified?QStringLiteral("public-vector check passed"):QStringLiteral("validating"),QLocale().toString(qulonglong(device.tested))));
    }
    m_deviceProgress->setText(deviceLines.join(QLatin1Char('\n')));
    if(s.running&&s.cuda&&m_stop->isEnabled())m_status->setText(verified<s.devices.size()?
        QStringLiteral("CUDA STARTUP · %1/%2 devices verified · search counters exclude self-tests").arg(verified).arg(s.devices.size()):
        QStringLiteral("CUDA SEARCH · GPU candidates only · wall-time rate includes setup and CPU verification"));
    if (s.running || !m_running) return;
    m_timer->stop();
    m_running = false;
    m_backend->setEnabled(true);
    for (QWidget* input : std::array<QWidget*, 5>{m_prefix, m_suffix, m_type, m_threads, m_restore}) input->setEnabled(true);
    m_stop->setEnabled(false);
    updateBackend();
    validatePattern();
    if (!s.error.isEmpty()) { m_status->setText(s.error); return; }
    if (auto key = m_search.takeResult()) {
        showResult(std::move(key));
        m_status->setText(QStringLiteral("FOUND · ownership verified · EXPORT AND VERIFY BACKUP BEFORE USE"));
    } else m_status->setText(QStringLiteral("STOPPED · no key found; worker scratch memory erased"));
}

void RiecoinVanityWorkspace::showResult(std::unique_ptr<KeyMaterial> key)
{
    m_result = std::move(key);
    m_backedUp = false;
    m_address->setText(m_result ? m_result->address() : QString());
    m_descriptor->setText(m_result ? m_result->publicDescriptor() : QString());
    m_copy->setEnabled(bool(m_result)); m_export->setEnabled(bool(m_result)); m_clear->setEnabled(bool(m_result));
}

void RiecoinVanityWorkspace::exportBackup()
{
    if (!m_result || m_running) return;
    if (QMessageBox::warning(this, QStringLiteral("Export unencrypted private key"),
        QStringLiteral("Anyone who obtains this PLAINTEXT backup can spend this address's funds. "
                       "Choose a private offline location, not a cloud-synced or shared folder. Continue?"),
        QMessageBox::Save | QMessageBox::Cancel, QMessageBox::Cancel) != QMessageBox::Save) return;
    const auto path = QFileDialog::getSaveFileName(this, QStringLiteral("New private Riecoin backup (never overwritten)"),
        QStringLiteral("riecoin-vanity-private-backup.txt"), QStringLiteral("Private key backup (*.txt)"));
    if (path.isEmpty()) return;
    QString error;
    if (!m_result->exportBackup(path, error)) { m_status->setText(error); return; }
    m_backedUp = true;
    m_status->setText(QStringLiteral("EXPORTED · owner-only plaintext backup · restore/verify it before depositing funds"));
}

void RiecoinVanityWorkspace::restore()
{
    if (m_running) return;
    const auto path = QFileDialog::getOpenFileName(this, QStringLiteral("Verify an existing Riecoin vanity backup"),
        QString(), QStringLiteral("Private key backup (*.txt);;All files (*)"));
    if (path.isEmpty()) return;
    QString error;
    auto key = KeyMaterial::restoreBackup(path, error);
    if (!key) { m_status->setText(error); return; }
    if (!mayDiscard()) return;
    showResult(std::move(key));
    m_backedUp = true;
    m_status->setText(QStringLiteral("RESTORED · address, descriptor checksum and Schnorr ownership verified · NO WALLET CHANGED"));
}
