// Exact Connect-4 solver (Pascal Pons' algorithm), used OFFLINE to build book.json.
// Input: one move sequence per line (digits 1-7, column 1 = left). Empty line = empty board.
// Output per line: 7 scores (one per column, "X" = illegal). Positive = side to move wins;
// score = number of stones the winner still has in hand when winning (bigger = faster win).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 7
#define H 6
#define MIN_SCORE (-(W * H) / 2 + 3)
#define MAX_SCORE ((W * H + 1) / 2 - 3)
typedef uint64_t u64;

static u64 bottom_mask, board_mask;
static inline u64 top_mask_col(int c) { return (UINT64_C(1) << (H - 1)) << c * (H + 1); }
static inline u64 bottom_mask_col(int c) { return UINT64_C(1) << c * (H + 1); }
static inline u64 column_mask(int c) { return ((UINT64_C(1) << H) - 1) << c * (H + 1); }

typedef struct { u64 cur, mask; int moves; } Pos;

static u64 winning(u64 p, u64 mask) {
  u64 r = (p << 1) & (p << 2) & (p << 3);
  u64 t;
  int s;
  int shifts[3] = {H + 1, H, H + 2};
  for (int i = 0; i < 3; i++) {
    s = shifts[i];
    t = (p << s) & (p << 2 * s);
    r |= t & (p << 3 * s);
    r |= t & (p >> s);
    t = (p >> s) & (p >> 2 * s);
    r |= t & (p << s);
    r |= t & (p >> 3 * s);
  }
  return r & (board_mask ^ mask);
}
static inline u64 possible(const Pos *P) { return (P->mask + bottom_mask) & board_mask; }
static inline int can_win_next(const Pos *P) { return (winning(P->cur, P->mask) & possible(P)) != 0; }
static u64 nonlosing(const Pos *P) {
  u64 pm = possible(P);
  u64 ow = winning(P->cur ^ P->mask, P->mask);
  u64 forced = pm & ow;
  if (forced) {
    if (forced & (forced - 1)) return 0;
    pm = forced;
  }
  return pm & ~(ow >> 1);
}
static inline void play(Pos *P, u64 move) {
  P->cur ^= P->mask;
  P->mask |= move;
  P->moves++;
}

// transposition table (upper bounds), Pons style
#define TT_SIZE 16777259u  // prime > 2^24
static uint32_t *tt_key;
static int8_t *tt_val;
static inline void tt_put(u64 key, int v) {
  unsigned i = key % TT_SIZE;
  tt_key[i] = (uint32_t)key;
  tt_val[i] = (int8_t)v;
}
static inline int tt_get(u64 key) {
  unsigned i = key % TT_SIZE;
  return tt_key[i] == (uint32_t)key ? tt_val[i] : 0;
}

static const int order[W] = {3, 2, 4, 1, 5, 0, 6};
static unsigned long long nodes;

static int negamax(const Pos *P, int alpha, int beta) {
  nodes++;
  u64 next = nonlosing(P);
  if (!next) return -(W * H - P->moves) / 2;
  if (P->moves >= W * H - 2) return 0;
  int min = -(W * H - 2 - P->moves) / 2;
  if (alpha < min) {
    alpha = min;
    if (alpha >= beta) return alpha;
  }
  int max = (W * H - 1 - P->moves) / 2;
  u64 key = P->cur + P->mask;
  int v = tt_get(key);
  if (v) max = v + MIN_SCORE - 1;
  if (beta > max) {
    beta = max;
    if (alpha >= beta) return beta;
  }
  // move sorter
  u64 mv[W];
  int sc[W], n = 0;
  for (int i = W - 1; i >= 0; i--) {
    u64 m = next & column_mask(order[i]);
    if (!m) continue;
    int s = __builtin_popcountll(winning(P->cur | m, P->mask));
    int j = n++;
    for (; j > 0 && sc[j - 1] > s; j--) { mv[j] = mv[j - 1]; sc[j] = sc[j - 1]; }
    mv[j] = m;
    sc[j] = s;
  }
  for (int k = n - 1; k >= 0; k--) {
    Pos P2 = *P;
    play(&P2, mv[k]);
    int s = -negamax(&P2, -beta, -alpha);
    if (s >= beta) return s;
    if (s > alpha) alpha = s;
  }
  tt_put(key, alpha - MIN_SCORE + 1);
  return alpha;
}

static int solve(const Pos *P) {
  if (can_win_next(P)) return (W * H + 1 - P->moves) / 2;
  int min = -(W * H - P->moves) / 2, max = (W * H + 1 - P->moves) / 2;
  while (min < max) {
    int med = min + (max - min) / 2;
    if (med <= 0 && min / 2 < med) med = min / 2;
    else if (med >= 0 && max / 2 > med) med = max / 2;
    int r = negamax(P, med, med + 1);
    if (r <= med) max = r; else min = r;
  }
  return min;
}

static int has_won(u64 p) {
  int shifts[4] = {H + 1, H, H + 2, 1};
  for (int i = 0; i < 4; i++) {
    u64 m = p & (p >> shifts[i]);
    if (m & (m >> 2 * shifts[i])) return 1;
  }
  return 0;
}

int main(void) {
  for (int c = 0; c < W; c++) bottom_mask |= bottom_mask_col(c);
  board_mask = bottom_mask * ((UINT64_C(1) << H) - 1);
  tt_key = calloc(TT_SIZE, 4);
  tt_val = calloc(TT_SIZE, 1);
  char line[256];
  while (fgets(line, sizeof line, stdin)) {
    Pos P = {0, 0, 0};
    int bad = 0;
    int single = (line[0] == 's');
    for (char *s = line + single; *s && *s != '\n' && *s != '\r'; s++) {
      int c = *s - '1';
      if (c < 0 || c >= W || (P.mask & top_mask_col(c))) { bad = 1; break; }
      u64 m = (P.mask + bottom_mask_col(c)) & column_mask(c);
      if (winning(P.cur, P.mask) & m) { bad = 1; break; }  // game already over
      play(&P, m);
    }
    if (bad) { printf("BAD\n"); fflush(stdout); continue; }
    if (single) { printf("%d\n", solve(&P)); fflush(stdout); continue; }
    for (int c = 0; c < W; c++) {
      if (P.mask & top_mask_col(c)) { printf("X "); continue; }
      u64 m = (P.mask + bottom_mask_col(c)) & column_mask(c);
      if (winning(P.cur, P.mask) & m) { printf("%d ", (W * H + 1 - P.moves) / 2); continue; }
      Pos P2 = P;
      play(&P2, m);
      printf("%d ", -solve(&P2));
    }
    printf("\n");
    fflush(stdout);
  }
  (void)has_won;
  return 0;
}
