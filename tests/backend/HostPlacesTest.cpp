// The memory that the server places at the addresses of its client: what it must give, and what it must leave alone.
#include <gvirtus/common/HostPlaces.h>

#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace host_places = gvirtus::common::host_places;

namespace {
void check(bool good, const char *what) {
    printf("%s %s\n", good ? "ok    " : "FAILED", what);
    if (!good) exit(1);
}
/** With the system, which says if the memory can be read: EFAULT otherwise. */
bool accessible(const char *address) {
    int ends[2];
    if (pipe(ends) != 0) exit(1);
    const bool good = write(ends[1], address, 1) == 1;
    close(ends[0]), close(ends[1]);
    return good;
}
}  // namespace

int main() {
    const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t size = 64 * page;
    char *const base = static_cast<char *>(mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    check(base != MAP_FAILED, "addresses for the test");
    const auto at = [&](size_t pages, size_t bytes = 0) {
        return reinterpret_cast<std::uint64_t>(base + pages * page + bytes);
    };

    check(!host_places::Take(at(1), page), "memory without access that is not a reservation is of someone else");
    host_places::Reserve(at(0), at(32));
    check(host_places::Take(at(1, 100), page), "a block that starts and ends inside a page");
    check(accessible(base + page) && accessible(base + 2 * page) && !accessible(base) && !accessible(base + 3 * page),
          "its two pages, and no other");
    memset(base + page + 100, 7, page);

    check(host_places::Take(at(2, 200), 3 * page), "a neighbour with a page in common");
    check(base[2 * page + 50] == 7 && base[3 * page] == 0, "the content of the first stays, new pages have zeros");
    check(host_places::Taken(at(1, 100)) && !host_places::Taken(at(1)), "a block is known by its first address");
    check(host_places::Return(at(1, 100)) && !host_places::Return(at(1, 100)), "returned once");
    check(!accessible(base + page) && accessible(base + 2 * page), "the page in common stays while it is in use");
    check(host_places::Return(at(2, 200)) && !accessible(base + 2 * page) && !accessible(base + 5 * page),
          "then it goes");
    void *const other = mmap(base + 2 * page, page, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(other != base + 2 * page, "the addresses are reserved again");

    check(!host_places::Take(at(30), 4 * page), "a block that ends in memory of someone else");
    check(!accessible(base + 30 * page), "leaves nothing behind");
    munmap(base + 32 * page, 32 * page);
#ifdef MAP_FIXED_NOREPLACE
    check(host_places::Take(at(30), 4 * page) && accessible(base + 33 * page), "reserved in part, free in part");
    check(host_places::Return(at(30)) && !accessible(base + 31 * page) && !accessible(base + 33 * page),
          "and returned");
#endif
    static char own[16];
    check(!host_places::Take(reinterpret_cast<std::uint64_t>(own), sizeof(own)), "the data of this process");
    for (const std::uint64_t wrong : {std::uint64_t{0}, ~std::uint64_t{0}, ~std::uint64_t{0} - 4096})
        check(!host_places::Take(wrong, page) && !host_places::Take(at(4), wrong), "a size or an address without sense");
    check(!accessible(base + 4 * page), "changes nothing");
    return 0;
}
