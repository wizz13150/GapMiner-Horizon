#include "riecoin_vanity_workspace.h"

#include <QApplication>
#include <QElapsedTimer>
#include <QComboBox>
#include <QListWidget>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QThread>

#include <cstdlib>
#include <iostream>

namespace {
void require(bool ok, const char* fixedMessage)
{
    if (!ok) { std::cerr << "FAIL " << fixedMessage << '\n'; std::exit(1); }
}
}
int main(int argc, char** argv)
{
    // Contract test only. No live Horizon, external GUI tools or display capture.
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    RiecoinVanityWorkspace workspace;
    auto* prefix = workspace.findChild<QLineEdit*>(QStringLiteral("vanityPrefix"));
    auto* start = workspace.findChild<QPushButton*>(QStringLiteral("vanityStart"));
    auto* stop = workspace.findChild<QPushButton*>(QStringLiteral("vanityStop"));
    auto* address = workspace.findChild<QLineEdit*>(QStringLiteral("vanityPublicAddress"));
    auto* descriptor = workspace.findChild<QLineEdit*>(QStringLiteral("vanityPublicDescriptor"));
    require(prefix && start && stop && address && descriptor, "existing-workspace controls wired");
    auto* backend=workspace.findChild<QComboBox*>(QStringLiteral("vanityBackend"));
    auto* type=workspace.findChild<QComboBox*>(QStringLiteral("vanityKeyType"));
    auto* gpus=workspace.findChild<QListWidget*>(QStringLiteral("vanityGpus"));
    require(backend&&type&&gpus&&backend->currentIndex()==0,"CPU default performs no GPU discovery");
    type->setCurrentIndex(1);backend->setCurrentIndex(1);
    require(type->currentIndex()==0&&!type->isEnabled()&&!start->isEnabled(),"CUDA explicitly rawtr and requires selection");
    // UI fixtures only: never click the discovery/start buttons in CUDA mode.
    for(const auto* id:{"GPU-11111111-1111-1111-1111-111111111111","GPU-22222222-2222-2222-2222-222222222222","GPU-33333333-3333-3333-3333-333333333333"}){
        auto* item=new QListWidgetItem(QString::fromLatin1(id),gpus);item->setData(Qt::UserRole,QString::fromLatin1(id));
        item->setFlags(item->flags()|Qt::ItemIsUserCheckable);item->setCheckState(Qt::Unchecked);
    }
    gpus->item(0)->setCheckState(Qt::Checked);gpus->item(2)->setCheckState(Qt::Checked);
    require(start->isEnabled()&&gpus->count()==3,"arbitrary multi-GPU checked selection");
    gpus->item(0)->setCheckState(Qt::Unchecked);gpus->item(2)->setCheckState(Qt::Unchecked);
    require(!start->isEnabled(),"empty GPU selection disables start");
    backend->setCurrentIndex(0);gpus->clear();
    require(type->isEnabled()&&start->isEnabled(),"CPU mode restored with no CUDA activity");
    auto* suffix=workspace.findChild<QLineEdit*>(QStringLiteral("vanitySuffix"));
    prefix->setText(QStringLiteral("PttnMe"));
    require(prefix->text()==QStringLiteral("pttnme")&&start->isEnabled(),"operator uppercase prefix visibly normalized");
    suffix->setText(QStringLiteral("ACE"));
    require(suffix->text()==QStringLiteral("ace")&&start->isEnabled(),"uppercase suffix visibly normalized");
    prefix->setText(QStringLiteral("I"));
    require(prefix->text()==QStringLiteral("i")&&!start->isEnabled(),"forbidden uppercase letter remains invalid after normalization");
    suffix->clear();
    prefix->setText(QStringLiteral("bad"));
    require(!start->isEnabled(), "impossible pattern disables start synchronously");
    prefix->setText(QStringLiteral("qqqqqqqq"));
    require(start->isEnabled(), "valid pattern enables start");
    start->click();
    require(!prefix->isEnabled() && stop->isEnabled(), "search running controls");
    QElapsedTimer t; t.start();
    int eventTicks = 0;
    while (t.elapsed() < 250) { app.processEvents(); ++eventTicks; QThread::msleep(1); }
    stop->click();
    while (!start->isEnabled() && t.elapsed() < 2000) { app.processEvents(); QThread::msleep(1); }
    require(start->isEnabled() && prefix->isEnabled() && eventTicks > 5, "responsive cancellation and input recovery");
    prefix->clear();
    start->click();
    t.restart();
    while (address->text().isEmpty() && t.elapsed() < 5000) { app.processEvents(); QThread::msleep(1); }
    require(address->text().startsWith(QStringLiteral("ric1p")), "UI receives generated real address");
    require(!descriptor->text().contains(QStringLiteral("prv")) && descriptor->text().startsWith(QStringLiteral("rawtr(")), "UI contains public descriptor only");
    for (auto* edit : workspace.findChildren<QLineEdit*>()) require(!edit->text().contains(QStringLiteral("prv")), "no private key in line edits");
    std::cout << "RIECOIN_VANITY_WORKSPACE_PASS responsive_event_ticks=" << eventTicks << " secrets_in_ui=0\n";
    return 0;
}
