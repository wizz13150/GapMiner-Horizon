#pragma once
#include "../../riecoin_external_observer.h"
#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>

// Observation only. The external miner remains the sole owner of GPU and pool.
class PrimecoinObserver {
public:
    QJsonObject poll() {
        const auto base=QCoreApplication::applicationDirPath();
        const auto path=qEnvironmentVariable("GAPMINER_PRIMECOIN_TELEMETRY",base+"/state/primecoin/telemetry.json");
        const auto own=pollCommon(QFileInfo(path).dir());if(!own.isEmpty())return own;
        QFile f(path);
        if(!f.open(QIODevice::ReadOnly)||f.size()>131072)return {};
        auto s=QJsonDocument::fromJson(f.readAll()).object();
        const qint64 age=QDateTime::currentMSecsSinceEpoch()-qint64(s["utc_ms"].toDouble());
        if(s["schema"].toString()!=QStringLiteral("primecoin-external-v1")||age<0||age>6000||
           !s["alive"].toBool()||!s["gpu_identity_valid"].toBool()||
           s["gpu_uuid"].toString()!=QStringLiteral("GPU-9b4a9af7-c0e9-a061-212b-9d31188a24ac"))return {};
        const auto p=RiecoinExternalObserver::inspectProcess(qint64(s["pid"].toDouble()));
        const auto exe=QDir::cleanPath(QDir::fromNativeSeparators(s["executable"].toString()));
        if(!p.alive||p.createdUtcMs!=qint64(s["created_utc_ms"].toDouble())||
           QDir::fromNativeSeparators(p.executable).compare(exe,Qt::CaseInsensitive)!=0)return {};
        const auto expected=QStringLiteral("a87f57a7ea22121a3dc280007a3dd8264adc997ee03f6d090bc187f4c914e02d");
        if(s["sha256"].toString()!=expected||s["mode"].toString()!=QStringLiteral("POOL REFERENCE"))return {};
        const QFileInfo info(exe);
        const auto key=exe+QString::number(info.size())+QString::number(info.lastModified().toMSecsSinceEpoch());
        if(key!=m_fileKey){
            QFile binary(exe);if(!binary.open(QIODevice::ReadOnly)||binary.size()>16777216)return {};
            QCryptographicHash hash(QCryptographicHash::Sha256);
            if(!hash.addData(&binary))return {};
            m_fileKey=key;m_fileValid=QString::fromLatin1(hash.result().toHex())==expected;
        }
        if(!m_fileValid)return {};
        QFile experiment(QFileInfo(path).dir().filePath("experiment.json"));
        if(experiment.open(QIODevice::ReadOnly)&&experiment.size()<=16384){
            const auto e=QJsonDocument::fromJson(experiment.readAll()).object();
            const auto experimentAge=QDateTime::currentMSecsSinceEpoch()-qint64(e["utc_ms"].toDouble());
            if(e["schema"].toString()=="common-arithmetic-experiment-v1"&&experimentAge>=0&&experimentAge<300000)
                s["experiment"]=e;
        }
        return s;
    }
private:
    QJsonObject pollCommon(const QDir& state) {
        const auto read=[](const QString& path,qint64 cap){QFile f(path);if(!f.open(QIODevice::ReadOnly)||f.size()>cap)return QJsonObject{};return QJsonDocument::fromJson(f.readAll()).object();};
        const auto manifest=read(state.filePath("common-attachment.json"),16384);
        auto s=read(state.filePath("common-telemetry.json"),131072);
        if(manifest["schema"].toString()!="primecoin-common-attachment-v1"||s["schema"].toString()!="primecoin-common-v1"||s["mode"].toString()!="COMMON ENGINE P0")return {};
        const auto age=QDateTime::currentMSecsSinceEpoch()-qint64(s["utc_ms"].toDouble());
        if(age<0||age>6000||!s["alive"].toBool()||s["gpu_uuid"].toString()!="GPU-9b4a9af7-c0e9-a061-212b-9d31188a24ac")return {};
        for(const auto* field:{"pid","created_utc_ms","run_id","executable","sha256","sources","code_root"})if(s[field]!=manifest[field])return {};
        const auto process=RiecoinExternalObserver::inspectProcess(qint64(s["pid"].toDouble()));
        const auto exe=QDir::cleanPath(QDir::fromNativeSeparators(s["executable"].toString()));
        if(!process.alive||process.createdUtcMs!=qint64(s["created_utc_ms"].toDouble())||QDir::fromNativeSeparators(process.executable).compare(exe,Qt::CaseInsensitive)!=0)return {};
        const QString python="C:/Users/wizz/AppData/Local/Programs/Python/Python310/python.exe";
        const QString expected="53e910971cbb20c3223cc44c696254ccfba9595dc4be8e16f56f6c954fff831f";
        if(exe.compare(python,Qt::CaseInsensitive)!=0||s["sha256"].toString()!=expected)return {};
        const auto code=QDir::cleanPath(state.absoluteFilePath("../../engines/common-prime"));
        if(QDir::cleanPath(QDir::fromNativeSeparators(s["code_root"].toString())).compare(code,Qt::CaseInsensitive)!=0)return {};
        const auto sources=s["sources"].toObject();
        QStringList names{"primecoin_miner.py","primecoin_pool.py","primecoin_pipeline.py","primecoin_verify.py","cuda_runtime.py","host_telemetry.py","affine_sieve.cu","primecoin_relations.cu","CommonMontgomery.cuh"};
        if(sources.contains("primecoin_gpu_verify.py")&&sources.contains("primecoin_canonical.cu"))
            names<<QStringLiteral("primecoin_gpu_verify.py")<<QStringLiteral("primecoin_canonical.cu");
        if(s["cuda_verifier"].toBool()&&names.size()!=11)return {};
        if(sources.size()!=names.size())return {};
        auto check=[this](const QString& path,const QString& sha){
            const QFileInfo info(path);if(!info.exists()||info.size()>1048576||sha.size()!=64)return false;
            const auto key=path+QString::number(info.size())+QString::number(info.lastModified().toMSecsSinceEpoch())+sha;
            if(m_commonHashes.contains(key))return m_commonHashes[key];
            QFile f(path);if(!f.open(QIODevice::ReadOnly))return false;
            const bool valid=QString::fromLatin1(QCryptographicHash::hash(f.readAll(),QCryptographicHash::Sha256).toHex())==sha;
            if(m_commonHashes.size()>32)m_commonHashes.clear();m_commonHashes[key]=valid;return valid;
        };
        if(!check(exe,expected))return {};
        for(const auto& name:names)if(!check(QDir(code).filePath(name),sources[name].toString()))return {};
        return s;
    }
    QHash<QString,bool> m_commonHashes;
    QString m_fileKey;bool m_fileValid{};
};
