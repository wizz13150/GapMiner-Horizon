#include "riecoin_vanity.h"
#include "riecoin_vanity_gpu_math.h"
#include <secp256k1.h>
#include <boost/multiprecision/cpp_int.hpp>
#include <QCoreApplication>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QDir>
#include <QThread>
#include <QTemporaryDir>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <future>
#include <random>
#include <set>
using namespace riecoin::vanity;
using namespace riecoin::vanity::gpu;
using boost::multiprecision::cpp_int;
using Bytes=std::array<unsigned char,32>;
namespace {
std::atomic<unsigned> checks{0};
void require(bool ok,const char* message) { ++checks; if (!ok) { std::cerr<<"FAIL "<<message<<'\n'; std::exit(1); } }
cpp_int integer(const Field& f) { cpp_int n=0; for (int i=7;i>=0;--i) { n<<=32; n+=f.v[i]; } return n; }
Field field(cpp_int n) { Field f; for (int i=0;i<8;++i) { f.v[i]=static_cast<U32>(n & 0xffffffff); n>>=32; } return f; }
Bytes bytes(cpp_int n) { Bytes b{}; for (int i=31;i>=0;--i) { b[i]=static_cast<unsigned char>(n & 255); n>>=8; } return b; }
Point point(secp256k1_context* ctx,const Bytes& scalar) {
    secp256k1_pubkey pub; if (!secp256k1_ec_pubkey_create(ctx,&pub,scalar.data())) return {};
    unsigned char raw[65]{}; size_t length=65;
    require(secp256k1_ec_pubkey_serialize(ctx,raw,&length,&pub,SECP256K1_EC_UNCOMPRESSED)==1,"Core public serialization");
    return {fromBytes(raw+1),fromBytes(raw+33),0};
}
Filter filter(const Pattern& p) {
    Filter f; std::copy(p.mask.begin(),p.mask.end(),f.mask); std::copy(p.value.begin(),p.value.end(),f.value);
    std::copy(p.symbols.begin(),p.symbols.end(),f.symbols); f.checksum=p.hasChecksum; return f;
}
struct Oracle {
    secp256k1_context* ctx; cpp_int base,order;
    void visit(int i,const Field& x,bool valid) {
        const auto expected=point(ctx,bytes((base+i+1)%order));
        require(valid==!expected.infinity,"walk valid/infinity exact");
        if (valid) require(equal(expected.x,x),"batch x equals independent libsecp256k1");
    }
};
bool wait(Search& s,int ms) { QElapsedTimer t;t.start();while(s.snapshot().running&&t.elapsed()<ms)QThread::msleep(2);return !s.snapshot().running; }
cpp_int publicSeed(unsigned device,unsigned lane) {
    // PUBLIC test scalars only: disjoint windows, far from n/2 and n, so
    // neither overlap nor the x-only P/-P symmetry can alias this fixture.
    return (cpp_int(device+1)<<40)+(cpp_int(lane)<<16);
}
void concurrentPublicVectors(const QStringList& ids) {
    struct Evidence { std::vector<Bytes> seeds, outputs; };
    std::vector<std::future<Evidence>> futures;
    for(int device=0;device<ids.size();++device) {
        const auto uuid=ids[device];
        futures.push_back(std::async(std::launch::async,[uuid,device]{
            auto* ctx=secp256k1_context_create(SECP256K1_CONTEXT_NONE);
            Evidence evidence;std::vector<Point> starts;
            std::array<Point,Batch> increments{};
            for(int i=0;i<Batch;++i)increments[i]=point(ctx,bytes(i+1));
            for(unsigned lane=0;lane<4;++lane){
                const auto start=point(ctx,bytes(publicSeed(device,lane)));starts.push_back(start);
                Bytes x{};toBytes(start.x,x.data());evidence.seeds.push_back(x);
            }
            try {
                Session session(uuid);Filter any{};session.initialize(starts,increments.data(),any);
                for(unsigned round=0;round<2;++round){
                    std::vector<unsigned char> oracle;const auto hit=session.run(round*Batch,&oracle);
                    require(hit.found&&hit.tested==4*Batch,"concurrent public GPU work count");
                    for(unsigned lane=0;lane<4;++lane)for(int i=0;i<Batch;++i){
                        const auto expected=point(ctx,bytes(publicSeed(device,lane)+round*Batch+i+1));
                        Bytes x{};toBytes(expected.x,x.data());const auto* observed=oracle.data()+(lane*Batch+i)*33;
                        require(observed[0]==1&&std::memcmp(observed+1,x.data(),32)==0,"each GPU public range matches CPU oracle");
                        if(hit.thread==lane&&hit.offset==round*Batch+unsigned(i+1))
                            require(std::memcmp(hit.x,x.data(),32)==0,"GPU hit identifies exact lane and offset");
                        evidence.outputs.push_back(x);
                    }
                }
            } catch(const DriverError& e) {
                std::cerr<<"CUDA_VECTOR_DRIVER_STATUS "<<e.code<<'\n';require(false,"concurrent public GPU vectors");
            } catch(...) { require(false,"concurrent public GPU vectors"); }
            secp256k1_context_destroy(ctx);return evidence;
        }));
    }
    std::set<Bytes> seeds,outputs;
    for(auto& future:futures){
        const auto evidence=future.get();
        for(const auto& seed:evidence.seeds)require(seeds.insert(seed).second,"public seed points distinct across GPU/lane identities");
        for(const auto& output:evidence.outputs)require(outputs.insert(output).second,"public output windows do not overlap across GPUs");
    }
    std::cout<<"CUDA_CONCURRENT_PUBLIC_RANGES_PASS devices="<<ids.size()<<" distinct_public_seeds="<<seeds.size()
        <<" distinct_outputs="<<outputs.size()<<" fixture_only=1\n";
}
void independentDeviceHits(const QStringList& ids) {
    // Production Search owns inaccessible locked CSPRNG seeds. This asserts
    // distinct returned keys, NOT an entropy audit of private seeds.
    std::vector<std::unique_ptr<Search>> searches;QString error;
    for(const auto& id:ids){
        auto search=std::make_unique<Search>();
        require(search->startCuda({}, {}, {id},error),"per-device real CSPRNG search starts");
        searches.push_back(std::move(search));
    }
    QElapsedTimer timer;timer.start();
    while(timer.elapsed()<15000){
        bool running=false;for(const auto& search:searches)running|=search->snapshot().running;
        if(!running)break;QThread::msleep(2);
    }
    std::set<QString> addresses;
    for(size_t i=0;i<searches.size();++i){
        const auto stats=searches[i]->snapshot();
        require(!stats.running&&stats.error.isEmpty()&&stats.found,"every selected device found a real key");
        require(stats.devices.size()==1&&stats.devices[0].uuid==ids[int(i)]&&stats.devices[0].verified&&stats.devices[0].tested>0,
            "per-device result has exact GPU identity and real work");
        auto key=searches[i]->takeResult();
        require(key&&key->type()==KeyType::RawTr&&key->verifyOwnership(),"each device result proves CPU/Schnorr ownership");
        require(addresses.insert(key->address()).second,"independent device CSPRNG results are distinct");
    }
    std::cout<<"CUDA_PER_DEVICE_CSPRNG_HITS_PASS distinct_results="<<addresses.size()<<" CPU_SCHNORR=1 secrets_output=0\n";
}
int generateCuda(const QStringList& args) {
    if(args.size()!=5){std::cerr<<"USAGE --cuda-generate <GPU-UUID> <prefix> <absolute-new-backup-path>\n";return 1;}
    const QString id=args[2],path=args[4];QString prefix=args[3];
    for(auto& ch:prefix)if(ch.unicode()>='A'&&ch.unicode()<='Z')ch=QChar(ch.unicode()+('a'-'A'));
    const QFileInfo destination(path);
    if(!destination.isAbsolute()||destination.exists()||!destination.dir().exists()){
        std::cerr<<"GENERATE_REJECTED backup must be a new absolute file in an existing private directory\n";return 1;
    }
    Pattern pattern;QString error;
    if(!Pattern::compile(prefix,{},pattern,error)){std::cerr<<"GENERATE_REJECTED "<<error.toStdString()<<'\n';return 1;}
    Search search;QElapsedTimer timer;timer.start();
    if(!search.startCuda(prefix,{}, {id},error)){std::cerr<<"GENERATE_REJECTED "<<error.toStdString()<<'\n';return 1;}
    std::cout<<"CUDA_GENERATE_STARTED mode=rawtr prefix="<<pattern.prefix.toStdString()<<" maximum_seconds=600 secrets_output=0\n"<<std::flush;
    qint64 nextProgress=5000;
    while(search.snapshot().running&&timer.elapsed()<600000){
        if(timer.elapsed()>=nextProgress){
            const auto s=search.snapshot();
            std::cout<<"CUDA_GENERATE_PROGRESS candidates="<<s.tested<<" seconds="<<s.elapsedSeconds<<" addresses_per_second="<<s.addressesPerSecond<<'\n'<<std::flush;
            nextProgress=timer.elapsed()+5000;
        }
        QThread::msleep(25);
    }
    if(search.snapshot().running)search.cancel();
    if(!wait(search,10000)){std::cerr<<"GENERATE_STOP_PENDING no address released; driver has not completed its finite batch\n";return 1;}
    const auto stats=search.snapshot();
    if(!stats.error.isEmpty()){std::cerr<<"GENERATE_FAILED "<<stats.error.toStdString()<<'\n';return 1;}
    auto key=search.takeResult();
    if(!key){std::cout<<"CUDA_GENERATE_TIMEOUT candidates="<<stats.tested<<" seconds="<<stats.elapsedSeconds<<" no_address_released=1\n";return 2;}
    Bytes output{};
    if(key->type()!=KeyType::RawTr||!decodeAddress(key->address(),output)||!pattern.matches(output)||!key->verifyOwnership()){
        std::cerr<<"GENERATE_VERIFICATION_FAILED no address released\n";return 1;
    }
    if(!key->exportBackup(path,error)){
        std::cerr<<"GENERATE_EXPORT_FAILED no address released; check private directory and CREATE_NEW target\n";return 1;
    }
    auto restored=KeyMaterial::restoreBackup(path,error);
    if(!restored||restored->address()!=key->address()||restored->type()!=KeyType::RawTr||!restored->verifyOwnership()){
        std::cerr<<"GENERATE_RESTORE_FAILED backup retained for diagnosis; no address released\n";return 1;
    }
    // The only public address disclosure occurs after durable private export and
    // restoration. No private key, seed, private descriptor or file data is printed.
    std::cout<<"CUDA_GENERATE_SAVED address="<<key->address().toStdString()<<" mode=rawtr candidates="<<stats.tested
        <<" seconds="<<stats.elapsedSeconds<<" addresses_per_second="<<stats.addressesPerSecond
        <<" CPU_SCHNORR_RESTORE=1 owner_only_CREATE_NEW=1 secrets_output=0\n";
    return 0;
}
int actualCuda(const QStringList& args) {
    // Explicit operator/root invocation only; never part of CTest/default QA.
    QStringList ids=args.mid(2); require(!ids.empty()&&ids.size()<=16,"one to sixteen explicit UUIDs required for bounded GPU test");
    QString error; Search search;
    require(search.startCuda(QStringLiteral("qqqqqqqqqqqqqqqq"),{},ids,error),"explicit CUDA start");
    QElapsedTimer t;t.start();
    while (t.elapsed()<10000 && search.snapshot().running) QThread::msleep(10);
    QElapsedTimer cancellation;cancellation.start();search.cancel(); require(wait(search,10000),"CUDA bounded cancellation");
    const auto stats=search.snapshot();
    if(!stats.error.isEmpty())std::cerr<<"CUDA_DIAGNOSTIC "<<stats.error.toStdString()<<'\n';
    require(stats.error.isEmpty()&&!stats.found,"CUDA search verified without error");
    require(stats.cuda&&stats.devices.size()==size_t(ids.size()),"selected CUDA device identity count");
    uint64_t sum=0;std::set<QString> observedDevices;
    for(const auto& d:stats.devices) {
        require(ids.contains(d.uuid)&&observedDevices.insert(d.uuid).second,"unique exact identity for every participating GPU");
        require(d.verified&&d.tested>0,"each selected GPU passed vectors and computed candidates"); sum+=d.tested;
        std::cout<<"CUDA_DEVICE uuid="<<d.uuid.toStdString()<<" candidates="<<d.tested<<'\n';
    }
    require(sum==stats.tested,"per-device counters sum exactly");
    std::cout<<"CUDA_REAL_SEARCH candidates="<<stats.tested<<" seconds="<<stats.elapsedSeconds
        <<" addresses_per_second="<<stats.addressesPerSecond<<" cancellation_ms="<<cancellation.elapsed()<<'\n';
    require(search.startCuda({},QStringLiteral("q"),ids,error),"real suffix GPU search start");
    require(wait(search,15000),"real GPU hit completed");
    require(search.snapshot().error.isEmpty(),"GPU hit no error");
    auto key=search.takeResult();
    require(key&&key->type()==KeyType::RawTr&&key->address().endsWith(QLatin1Char('q'))&&key->verifyOwnership(),"GPU hit CPU/Core/Schnorr verified");
    QTemporaryDir temporary;require(temporary.isValid(),"private roundtrip temporary directory");
    const auto backup=temporary.filePath(QStringLiteral("ephemeral-gpu-test-key.txt"));
    require(key->exportBackup(backup,error),"GPU hit private backup CREATE_NEW");
    require(!key->exportBackup(backup,error),"GPU backup never overwritten");
    auto restored=KeyMaterial::restoreBackup(backup,error);
    require(restored&&restored->address()==key->address()&&restored->type()==KeyType::RawTr&&restored->verifyOwnership(),"GPU backup descriptor/ownership restore");
    restored.reset();
    // Do not print/export even this disposable test key or its address.
    key.reset(); std::cout<<"CUDA_REAL_HIT_PASS secrets_output=0 checks="<<checks.load()<<'\n';
    if(ids.size()>1){concurrentPublicVectors(ids);independentDeviceHits(ids);}
    std::cout<<"CUDA_ALL_REQUESTED_GATES_PASS devices="<<ids.size()<<" checks="<<checks.load()<<" secrets_output=0\n";
    return 0;
}
}
int main(int argc,char** argv) {
    QCoreApplication app(argc,argv);
    if(app.arguments().size()>1) {
        if(app.arguments()[1]==QStringLiteral("--cuda-generate"))return generateCuda(app.arguments());
        require(app.arguments()[1]==QStringLiteral("--cuda-run"),"unknown arguments cannot launch a GPU");
        return actualCuda(app.arguments());
    }
    QElapsedTimer timer; timer.start();
    const cpp_int prime=(cpp_int(1)<<256)-(cpp_int(1)<<32)-977;
    const cpp_int order("0xfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141");
    std::set<cpp_int> publicRanges;
    for(unsigned device=0;device<3;++device)for(unsigned lane=0;lane<4;++lane){
        const auto seed=publicSeed(device,lane);
        require(seed>0&&seed+2*Batch<order/2,"public multi-device fixture avoids x-only symmetry and wrap");
        for(int offset=1;offset<=2*Batch;++offset)
            require(publicRanges.insert(seed+offset).second,"public multi-device seed windows are disjoint offline");
    }
    // Deterministic PRNG for PUBLIC arithmetic fixtures only, never key generation.
    std::mt19937_64 random(0x12320260826ULL);
    std::vector<cpp_int> edges{0,1,2,977,(cpp_int(1)<<32)-1,(cpp_int(1)<<64)-1,prime-2,prime-1};
    for(int trial=0;trial<2400;++trial) {
        Field a{},b{}; for(int i=0;i<8;++i){a.v[i]=U32(random());b.v[i]=U32(random());} normalize(a);normalize(b);
        if(trial<int(edges.size()*edges.size())){a=field(edges[trial/edges.size()]);b=field(edges[trial%edges.size()]);}
        const cpp_int ai=integer(a),bi=integer(b);
        require(integer(add(a,b))==(ai+bi)%prime,"field addition oracle");
        require(integer(sub(a,b))==(ai-bi+prime)%prime,"field subtraction oracle");
        require(integer(mul(a,b))==(ai*bi)%prime,"field multiplication/reduction oracle");
        Bytes raw{};toBytes(a,raw.data());require(equal(a,fromBytes(raw.data())),"big-endian field roundtrip");
        if(trial<96&&!zero(a))require(integer(inverse(a))==boost::multiprecision::powm(ai,prime-2,prime),"field inverse oracle");
    }
    auto* ctx=secp256k1_context_create(SECP256K1_CONTEXT_NONE);
    std::array<Point,Batch> increments{};for(int i=0;i<Batch;++i)increments[i]=point(ctx,bytes(i+1));
    std::vector<cpp_int> starts{0,1,2,63,64,65,order-1,order-63,order-64,order-65};
    for(int j=0;j<16;++j){cpp_int n=0;for(int i=0;i<4;++i){n<<=64;n+=random();}starts.push_back(n%order);}
    for(const auto& base:starts) {
        auto state=point(ctx,bytes(base));
        for(int round=0;round<3;++round) {
            Oracle oracle{ctx,base+round*Batch,order};walkBatch(state,increments.data(),oracle);
            const auto expected=point(ctx,bytes((base+(round+1)*Batch)%order));
            require(state.infinity==expected.infinity,"next batch infinity exact");
            if(!state.infinity)require(equal(state.x,expected.x)&&equal(state.y,expected.y),"next batch point exact");
        }
    }
    QString error;
    for(int trial=0;trial<160;++trial) {
        const auto p=point(ctx,bytes(1+trial));Bytes x{};toBytes(p.x,x.data());const auto address=encodeAddress(x);
        Pattern pattern;
        const auto prefix=address.mid(5,trial%53),suffix=address.right(trial%12);
        require(Pattern::compile(prefix,suffix,pattern,error),"GPU valid filter compiles");
        const auto f=filter(pattern);require(matches(f,x.data()),"GPU own payload/checksum matches");
        for(int j=0;j<24;++j){for(auto& b:x)b=random()&255;require(matches(f,x.data())==pattern.matches(x),"GPU mask/checksum matches CPU exactly");}
    }
    // Fault injection at the actual production accelerator trust boundary.
    // These are fixed, PUBLIC test scalars, not generated user secrets.
    Pattern any;require(Pattern::compile({}, {},any,error),"unconstrained verifier filter");
    const auto seed=bytes(7);Bytes reported{};toBytes(point(ctx,bytes(16)).x,reported.data());
    auto verified=KeyMaterial::fromCudaHit(seed,9,reported,any,error);
    require(verified&&verified->verifyOwnership(),"accelerator hit reconstructs exact spendable key");
    auto corrupted=reported;corrupted[5]^=1;
    require(!KeyMaterial::fromCudaHit(seed,9,corrupted,any,error),"corrupt accelerator output never released");
    require(!KeyMaterial::fromCudaHit(seed,10,reported,any,error),"wrong accelerator counter never released");
    require(!KeyMaterial::fromCudaHit(seed,0,reported,any,error),"zero counter rejected");
    require(!KeyMaterial::fromCudaHit(seed,(uint64_t(1)<<32)+1,reported,any,error),"counter beyond finite seed walk rejected");
    require(!KeyMaterial::fromCudaHit(bytes(0),9,reported,any,error),"invalid accelerator seed rejected");
    require(!KeyMaterial::fromCudaHit(bytes(order-1),1,reported,any,error),"scalar wrap to zero rejected");
    Pattern wrong;const auto first=encodeAddress(reported)[5];
    require(Pattern::compile(first==QLatin1Char('q')?QStringLiteral("p"):QStringLiteral("q"),{},wrong,error),"mismatching filter compiles");
    require(!KeyMaterial::fromCudaHit(seed,9,reported,wrong,error),"GPU false-positive pattern rejected independently");
    Bytes wrap{};toBytes(increments[0].x,wrap.data());
    require(bool(KeyMaterial::fromCudaHit(bytes(order-1),2,wrap,any,error)),"nonzero group wrap verified exactly");
    secp256k1_context_destroy(ctx);
    Search s;
    require(!s.startCuda({}, {}, {},error),"empty GPU selection rejected offline");
    require(!s.startCuda({}, {}, {QStringLiteral("GPU-not-an-identity")},error),"invalid UUID rejected offline");
    const QString id=QStringLiteral("GPU-12345678-1234-1234-1234-123456789abc");
    require(!s.startCuda({}, {}, {id,id.toUpper()},error),"duplicate UUID rejected offline");
    require(!s.startCuda(QStringLiteral("wizz"), {}, {id},error),"impossible pattern rejected before driver use");
    require(!s.snapshot().running&&s.snapshot().tested==0,"invalid starts performed zero work");
    std::cout<<"RIECOIN_VANITY_GPU_OFFLINE_ORACLE_PASS checks="<<checks<<" elapsed_ms="<<timer.elapsed()
        <<" GPU_EXECUTION=0 embedded_image="<<cudaKernelEmbedded()<<'\n';
}
