template<class Push>
void compute(float x, float y, Push push) {
    push(16, x + y);
    push(17, x - y);
}
