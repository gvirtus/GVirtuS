/**
 * TLS 1.3 with an external pre-shared key and ephemeral Diffie-Hellman, on top of
 * any transport. There are no certificates to manage, and recorded traffic stays
 * secret even if the key is disclosed later.
 */
#include <gvirtus/communicators/Security.h>

#include <openssl/bio.h>
#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/ssl.h>
#include <sys/stat.h>
#if defined(__linux__) && defined(__aarch64__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <vector>

using gvirtus::communicators::Communicator;

namespace {
constexpr char kIdentity[] = "gvirtus";
constexpr char kLabel[] = "GVirtuS pre-shared key v1";
constexpr size_t kMinimumKey = 32;       // characters: 128 bits written in hexadecimal
constexpr size_t kRecord = 16 * 1024;    // largest TLS record
#ifndef GVIRTUS_TLS_KEY_RECORDS
// RFC 8446, 5.5: a key of AES-GCM is safe for 2^24.5 records. OpenSSL counts them, but leaves the renewal to us.
#define GVIRTUS_TLS_KEY_RECORDS (1ull << 22)
#endif
constexpr unsigned long long kKeyRecords = GVIRTUS_TLS_KEY_RECORDS;
constexpr unsigned char kSuite[] = {0x13, 0x01};  // TLS_AES_128_GCM_SHA256: fixes the hash

std::string openssl_error() {
    const unsigned long code = ERR_get_error();
    ERR_clear_error();
    if (code == 0) return "connection closed";
    char text[256];
    ERR_error_string_n(code, text, sizeof(text));
    return text;
}

std::vector<unsigned char> load_key(const std::string &path) {
    struct stat info {};
    if (stat(path.c_str(), &info) != 0) throw "Security: cannot read the key file '" + path + "'.";
    if (info.st_mode & (S_IRWXG | S_IRWXO))
        throw "Security: the key file '" + path + "' is accessible to other users (use chmod 600).";
    std::ifstream file(path, std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    while (!content.empty() && isspace(static_cast<unsigned char>(content.back()))) content.pop_back();
    if (content.size() < kMinimumKey)
        throw "Security: the key in '" + path + "' is too short (create one with: openssl rand -hex 32).";
    content.insert(0, kLabel, sizeof(kLabel));
    std::vector<unsigned char> key(32);
    unsigned size = 0;
    const bool ok = EVP_Digest(content.data(), content.size(), key.data(), &size, EVP_sha256(), nullptr) == 1;
    OPENSSL_cleanse(&content[0], content.size());
    if (!ok || size != key.size()) throw "Security: " + openssl_error();
    return key;
}

/** AES needs hardware support to be fast; the Raspberry Pi up to 4 has none. */
const char *suites() {
#if defined(__linux__) && defined(__aarch64__)
    if (!(getauxval(AT_HWCAP) & HWCAP_AES)) return "TLS_CHACHA20_POLY1305_SHA256:TLS_AES_128_GCM_SHA256";
#endif
    return "TLS_AES_128_GCM_SHA256:TLS_CHACHA20_POLY1305_SHA256";
}

class SecureCommunicator : public Communicator {
 public:
    SecureCommunicator(std::shared_ptr<Communicator> connection, bool encrypt, bool server, const std::string &key_file,
                       const std::string &session)
        : mConnection(std::move(connection)), mKey(load_key(key_file)) {
        mContext = SSL_CTX_new(server ? TLS_server_method() : TLS_client_method());
        if (mContext == nullptr) throw "Security: " + openssl_error();
        try {
            Handshake(server);
            Confirm(server, session);
        } catch (...) {
            Release();
            throw;
        }
        if (!encrypt) Release();  // from here on, the plain connection
    }
    ~SecureCommunicator() override {
        Close();
        Release();
    }

    void Serve() override {}
    const Communicator *Accept() const override { return nullptr; }
    void Connect() override {}

    size_t Read(char *buffer, size_t size) override {
        if (mSsl == nullptr) return mConnection->Read(buffer, size);
        Flush();
        size_t received = 0;
        while (received < size) {
            size_t count = 0;
            if (SSL_read_ex(mSsl, buffer + received, size - received, &count) != 1) {
                if (mEnd || SSL_get_error(mSsl, 0) == SSL_ERROR_ZERO_RETURN) {
                    ERR_clear_error();
                    return received;
                }
                Raise();
            }
            received += count;
        }
        return received;
    }

    size_t Write(const char *buffer, size_t size) override {
        if (mSsl == nullptr) return mConnection->Write(buffer, size);
        // One record per request, not one per field.
        if (mPending.size() + size <= kRecord) {
            mPending.insert(mPending.end(), buffer, buffer + size);
            return size;
        }
        Flush();
        Encrypt(buffer, size);
        return size;
    }

    void Sync() override {
        Flush();
        mConnection->Sync();
    }

    void Close() override {
        if (mConnection == nullptr) return;
        if (mSsl != nullptr && mError.empty() && !mEnd) {
            try {
                Flush();
                SSL_shutdown(mSsl);
            } catch (const std::string &) {
                // The peer is gone.
            }
            ERR_clear_error();
        }
        mConnection->Close();
    }

    bool PeerClosed() const override { return mConnection->PeerClosed(); }
    std::string to_string() override { return "secure " + mConnection->to_string(); }

 private:
    static SecureCommunicator *Of(const SSL *ssl) { return static_cast<SecureCommunicator *>(SSL_get_app_data(ssl)); }

    // The transport seen by OpenSSL. TLS asks for the exact size of what it needs.
    static int BioWrite(BIO *bio, const char *data, int size) {
        auto *self = static_cast<SecureCommunicator *>(BIO_get_data(bio));
        try {
            return static_cast<int>(self->mConnection->Write(data, static_cast<size_t>(size)));
        } catch (const std::string &e) {
            self->mError = e;
            return -1;
        }
    }
    static int BioRead(BIO *bio, char *data, int size) {
        auto *self = static_cast<SecureCommunicator *>(BIO_get_data(bio));
        try {
            const size_t count = self->mConnection->Read(data, static_cast<size_t>(size));
            if (count == 0) self->mEnd = true;
            return static_cast<int>(count);
        } catch (const std::string &e) {
            self->mError = e;
            return -1;
        }
    }
    static long BioControl(BIO *bio, int command, long, void *) {
        if (command != BIO_CTRL_FLUSH) return 0;
        auto *self = static_cast<SecureCommunicator *>(BIO_get_data(bio));
        try {
            self->mConnection->Sync();
            return 1;
        } catch (const std::string &e) {
            self->mError = e;
            return 0;
        }
    }
    static BIO_METHOD *Method() {
        static BIO_METHOD *method = [] {
            BIO_METHOD *m = BIO_meth_new(BIO_get_new_index() | BIO_TYPE_SOURCE_SINK, "gvirtus");
            BIO_meth_set_write(m, BioWrite);
            BIO_meth_set_read(m, BioRead);
            BIO_meth_set_ctrl(m, BioControl);
            return m;
        }();
        return method;
    }

    SSL_SESSION *KeySession(SSL *ssl) const {
        const SSL_CIPHER *cipher = SSL_CIPHER_find(ssl, kSuite);
        SSL_SESSION *session = SSL_SESSION_new();
        if (cipher == nullptr || session == nullptr ||
            SSL_SESSION_set1_master_key(session, mKey.data(), mKey.size()) != 1 ||
            SSL_SESSION_set_cipher(session, cipher) != 1 ||
            SSL_SESSION_set_protocol_version(session, TLS1_3_VERSION) != 1) {
            SSL_SESSION_free(session);
            return nullptr;
        }
        return session;
    }
    static int UseKey(SSL *ssl, const EVP_MD *digest, const unsigned char **id, size_t *size, SSL_SESSION **session) {
        *session = nullptr;
        if (digest != nullptr && EVP_MD_type(digest) != EVP_MD_type(EVP_sha256())) return 0;
        *session = Of(ssl)->KeySession(ssl);
        *id = reinterpret_cast<const unsigned char *>(kIdentity);
        *size = strlen(kIdentity);
        return *session != nullptr;
    }
    static int FindKey(SSL *ssl, const unsigned char *id, size_t size, SSL_SESSION **session) {
        *session = nullptr;
        if (size == strlen(kIdentity) && memcmp(id, kIdentity, size) == 0) *session = Of(ssl)->KeySession(ssl);
        return 1;
    }

    void Handshake(bool server) {
        SSL_CTX_set_min_proto_version(mContext, TLS1_3_VERSION);
        SSL_CTX_set_ciphersuites(mContext, suites());
        SSL_CTX_set_num_tickets(mContext, 0);  // nothing may follow the handshake
        SSL_CTX_set_session_cache_mode(mContext, SSL_SESS_CACHE_OFF);
        if (server)
            SSL_CTX_set_psk_find_session_callback(mContext, FindKey);
        else {
            SSL_CTX_set_psk_use_session_callback(mContext, UseKey);
            // A server without the key could only offer a certificate: refuse it.
            SSL_CTX_set_verify(mContext, SSL_VERIFY_PEER, nullptr);
        }
        mSsl = SSL_new(mContext);
        BIO *bio = BIO_new(Method());
        if (mSsl == nullptr || bio == nullptr) throw "Security: " + openssl_error();
        BIO_set_data(bio, this);
        BIO_set_init(bio, 1);
        SSL_set_bio(mSsl, bio, bio);
        SSL_set_app_data(mSsl, this);
        if ((server ? SSL_accept(mSsl) : SSL_connect(mSsl)) != 1 || SSL_session_reused(mSsl) != 1)
            throw "Security: the peer was not authenticated: " + (mError.empty() ? openssl_error() : mError) + ".";
    }

    /** Both sides must mean the same session, whose name travelled in clear. */
    void Confirm(bool server, const std::string &session) {
        std::string name(256, '\0');
        if (session.size() > name.size()) throw std::string("Security: session name too long.");
        if (!server) {
            session.copy(&name[0], session.size());
            Write(name.data(), name.size());
            Sync();
        }
        std::string reply(server ? name.size() : 1, '\0');
        if (Read(&reply[0], reply.size()) != reply.size())
            throw std::string("Security: refused by the peer: different key or mode?");
        if (server) {
            session.copy(&name[0], session.size());
            if (reply != name) throw std::string("Security: request for a different session.");
            Write("\1", 1);
            Sync();
        }
    }

    void Encrypt(const char *data, size_t size) {
        if (size == 0) return;
        size_t written = 0;
        mRecords += (size - 1) / kRecord + 1;
        if (mRecords > kKeyRecords) {
            // Our direction only: the peer counts its own. The message goes out with the next record.
            if (SSL_key_update(mSsl, SSL_KEY_UPDATE_NOT_REQUESTED) != 1) Raise();
            mRecords = (size - 1) / kRecord + 1;
        }
        if ( SSL_write_ex(mSsl, data, size, &written) != 1) Raise();
    }
    void Flush() {
        if (mPending.empty()) return;
        std::vector<char> pending;
        pending.swap(mPending);
        Encrypt(pending.data(), pending.size());
        pending.clear();
        mPending.swap(pending);  // keep the allocation
    }
    [[noreturn]] void Raise() {
        if (mError.empty()) mError = "Security: " + openssl_error() + ".";
        throw mError;
    }
    void Release() {
        SSL_free(mSsl);
        SSL_CTX_free(mContext);
        mSsl = nullptr;
        mContext = nullptr;
        if (!mKey.empty()) OPENSSL_cleanse(mKey.data(), mKey.size());
        mKey.clear();
    }

    std::shared_ptr<Communicator> mConnection;
    std::vector<unsigned char> mKey;
    std::vector<char> mPending;
    SSL_CTX *mContext = nullptr;
    SSL *mSsl = nullptr;
    unsigned long long mRecords = 0;  // written with the present key
    std::string mError;
    bool mEnd = false;
};
}  // namespace

extern "C" void gvirtus_check_key(const std::string &key_file) {
    auto key = load_key(key_file);
    OPENSSL_cleanse(key.data(), key.size());
}

extern "C" Communicator *gvirtus_protect(std::shared_ptr<Communicator> connection, bool encrypt, bool server,
                                         const std::string &key_file, const std::string &session) {
    return new SecureCommunicator(std::move(connection), encrypt, server, key_file, session);
}
